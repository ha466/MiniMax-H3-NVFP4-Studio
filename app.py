"""MiniMax-H3 `t2va` / `fl2va`, split deployment — the denoising half."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import traceback
import uuid
from functools import cache

# Before anything that could initialize CUDA: `import spaces` patches `torch.cuda` so the 72 GiB load can happen at
# startup rather than on GPU time.
import spaces
from fastapi.responses import HTMLResponse
from gradio import Request, Server
from gradio.data_classes import FileData

MODEL_REPO = os.environ.get("H3_MODEL_REPO", "MiniMaxAI/MiniMax-H3")
CONDITIONER_SPACE = os.environ.get("H3_CONDITIONER", "multimodalart/qwen3vl-conditioner")
# `pack` places the transformer at startup, `lazy` moves everything on the first GPU call, `offload` hands placement to
# `ComponentsManager.enable_auto_cpu_offload`.
PLACEMENT = os.environ.get("H3_PLACEMENT", "pack").lower()
# cuDNN's fused attention is the default backend; performance depends on the GPU and request shape.
ATTENTION = os.environ.get("H3_ATTENTION", "_native_cudnn").lower()
GPU_SIZE = os.environ.get("H3_GPU_SIZE", "xlarge")

# Must stay identical to the conditioner's table: the *label* goes over the wire, so a canvas that half does not know
# is rejected there and surfaces as a failure here.
CANVASES = {
    # 16:9
    "960x544 · 16:9 fast": (544, 960),
    "1024x576 · 16:9 fast": (576, 1024),
    "1152x640 · 16:9": (640, 1152),
    "1280x704 · 16:9": (704, 1280),
    "1344x768 · 16:9 full": (768, 1344),
    # 9:16
    "544x960 · 9:16 fast": (960, 544),
    "640x1152 · 9:16": (1152, 640),
    "768x1344 · 9:16 full": (1344, 768),
    # 1:1
    "544x544 · 1:1 fast": (544, 544),
    "768x768 · 1:1 full": (768, 768),
    # 4:3 / 3:4
    "768x576 · 4:3 fast": (576, 768),
    "1024x768 · 4:3 full": (768, 1024),
    "576x768 · 3:4 fast": (768, 576),
    "768x1024 · 3:4 full": (1024, 768),
    # 21:9
    "1152x512 · 21:9 fast": (512, 1152),
    "1536x672 · 21:9 full": (672, 1536),
}
DEFAULT_CANVAS = "960x544 · 16:9 fast"
FPS, FRAMES_PER_CHUNK, LATENTS_PER_CHUNK = 24, 17, 5
# It is the *snapped* frame count the ceiling has to hold for: 15 s is 360 frames, which rounds up to 362, i.e.
# 15.083 s, and is refused.
MIN_UI_DURATION, MAX_UI_DURATION = 2, 14


def snap_frames(seconds: float) -> int:
    """The frame count MiniMax-H3's video VAE can decode: the next `17 * n + 5` at 24 fps."""
    frames = max(1, round(float(seconds) * FPS))
    while frames % FRAMES_PER_CHUNK != LATENTS_PER_CHUNK:
        frames += 1
    return frames


def lower_duration_floor(seconds: float = MIN_UI_DURATION) -> None:
    """Let the pipeline generate below its 5 s floor. 56 frames (2.33 s) is fine on the released checkpoint."""
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline

    MiniMaxH3ModularPipeline.min_duration = property(lambda self: float(seconds))


OUTPUT_DIR = os.path.join(tempfile.gettempdir(), "h3-outputs")

PIPE = None
REF_PIPE = None
MANAGER = None
LOAD_ERROR: str | None = None
LOADED_IN: float | None = None
LORA_STATUS: str | None = None
_MODEL_LOCK = threading.RLock()


def status() -> str:
    if LOAD_ERROR:
        return LOAD_ERROR
    if PIPE is None:
        return f"Loading `{MODEL_REPO}` (transformer + VAEs, 77.3 GB). Watch the Space logs."
    import h3_aoti

    return (
        f"Ready · transformer **bfloat16** + VAEs **float32**, unquantized · placement `{PLACEMENT}` · attention `{ATTENTION}` · "
        f"{h3_aoti.status(PIPE.transformer)} · {LORA_STATUS or 'no LoRA'} · loaded in {LOADED_IN:.0f}s · "
        f"conditioner `{CONDITIONER_SPACE}`"
    )


def load_models() -> str | None:
    """Load the denoising half at startup.
    `MiniMaxH3GeneratorBlocks` declares `transformer`, `vae`, `audio_vae`, the two schedulers and `video_processor`,
    so `load_components` fetches exactly those subfolders — `text_encoder/` and `transformer_ref/` are never touched.
    Both autoencoders carry `_keep_in_fp32_modules` over every module and stay float32: a bfloat16 audio VAE decodes
    the soundtrack roughly 20 dB too quiet.
    """
    global PIPE, REF_PIPE, MANAGER, LOAD_ERROR, LOADED_IN, LORA_STATUS

    if PIPE is not None or LOAD_ERROR is not None:
        return LOAD_ERROR

    started = time.time()
    try:
        import torch
        from diffusers import ComponentsManager

        from h3_split_blocks import MiniMaxH3GeneratorBlocks

        lower_duration_floor()
        manager = ComponentsManager()
        blocks = MiniMaxH3GeneratorBlocks()
        print(f"[gen] loading {[c.name for c in blocks.expected_components]} from {MODEL_REPO} ...", flush=True)
        pipe = blocks.init_pipeline(MODEL_REPO, components_manager=manager, collection="h3")
        pipe.load_components(dtype=torch.bfloat16)

        # Load the enabled Turbo LoRAs and rebuild the selected weights from an immutable base before AoTI patches
        # the blocks. Each LoRA family has its own loading switch; H3_LORA_DEFAULT selects the startup state.
        import h3_lora

        LORA_STATUS = h3_lora.apply_lora(pipe.transformer)
        if LORA_STATUS:
            print(f"[gen] {LORA_STATUS}", flush=True)

        # Reference audio encoding needs native attention in the FP32 autoencoders.
        pipe.vae.set_attention_backend("native")
        pipe.audio_vae.set_attention_backend("native")
        pipe.transformer.set_attention_backend(ATTENTION)

        # Still startup, still free: an AoTI package carries no weights and opens its archive lazily inside the GPU
        # worker. Off unless `H3_AOTI=1`.
        import h3_aoti

        h3_aoti.maybe_load(pipe.transformer)

        from h3_reference import build_shared_reference_pipeline

        reference_pipe = build_shared_reference_pipeline(pipe, MODEL_REPO)

        if PLACEMENT == "pack":
            # Scoped to the transformer. `spaces` packs every startup-resident CUDA tensor into a second on-disk copy,
            # and packing all 77.3 GB busts the 150 GB storage quota; the 61.7 GB transformer alone fits. The ~10 GB of
            # fp32 VAEs move on the first GPU call instead.
            pipe.transformer.to("cuda")

        if PLACEMENT == "offload":
            manager.enable_auto_cpu_offload(device="cuda")
            _arm_decode_hooks(pipe)

        PIPE, REF_PIPE, MANAGER = pipe, reference_pipe, manager
        LOADED_IN = time.time() - started
        print(f"[gen] ready in {LOADED_IN:.0f}s", flush=True)
    except Exception as error:
        traceback.print_exc()
        LOAD_ERROR = f"**Loading `{MODEL_REPO}` failed** after {time.time() - started:.0f}s: `{type(error).__name__}: {error}`"
    return LOAD_ERROR


def _arm_decode_hooks(pipe):
    """Make offload placement run for direct VAE encode and decode calls in either workflow."""
    for name in ("vae", "audio_vae"):
        module = getattr(pipe, name)
        for method in ("encode", "decode"):
            inner = getattr(module, method)

            def armed(*args, _module=module, _inner=inner, **kwargs):
                hook = getattr(_module, "_hf_hook", None)
                if hook is not None:
                    hook.pre_forward(_module)
                return _inner(*args, **kwargs)

            setattr(module, method, armed)


@cache
def conditioner():
    """The other half, over the gradio API. Used only when the caller's token could not be extracted; the booking is
    then billed to this Space's pod IP and its small shared quota."""
    from gradio_client import Client

    return Client(CONDITIONER_SPACE)


def conditioner_client(ip_token):
    """A conditioner client billed to the caller. `LocalContext`-based token forwarding is not reliable in Server
    mode, so the `x-ip-token` header is extracted from the incoming request and passed explicitly (per the gradio
    ZeroGPU docs); a per-request Client is cheap next to a 45s encode."""
    if not ip_token:
        return conditioner()
    from gradio_client import Client

    return Client(CONDITIONER_SPACE, headers={"x-ip-token": ip_token})


def encode_remote(prompt, image_path, last_image_path, canvas, num_frames, rewrite_prompt=False, ip_token=None, references=None):
    """`/encode` on the conditioner Space: a safetensors file holding `prompt_embeds` + `text_token_tags`, with the
    resolved `height` / `width` / `num_frames` in its metadata, plus the plan. `canvas` is the label."""
    from gradio_client import handle_file
    from safetensors import safe_open

    inputs = dict(prompt=prompt, canvas=canvas, num_frames=num_frames, rewrite_prompt=bool(rewrite_prompt))
    if references is None:
        inputs.update(image_path=handle_file(image_path) if image_path else None,
                      last_image_path=handle_file(last_image_path) if last_image_path else None, api_name="/encode")
    else:
        inputs.update(media=[handle_file(entry["path"]) for entry in references],
                      kinds=",".join(entry["kind"] for entry in references), api_name="/encode_ref2va")
    path, plan = conditioner_client(ip_token).predict(**inputs)
    with safe_open(path, framework="pt") as handle:
        metadata = handle.metadata()
        return handle.get_tensor("prompt_embeds"), handle.get_tensor("text_token_tags"), metadata, plan


# Estimated GPU booking duration from the packed video rows: linear for the matmuls and quadratic for attention.
# These historical coefficients are a scheduling estimate, not an inference-time guarantee; AoTI is optional.
_DUR_B, _DUR_C = 1.1745e-4, 3.8396e-9
# The two resident decoders and the mux, which scale with the output rather than with the step count.
_DECODE_BASE, _DECODE_PER_DEFAULT_CANVAS, _DEFAULT_CANVAS_PIXELS = 15, 15, 960 * 544 * 124
# `pack` mode: only the ~10 GB of VAEs move on a cold worker.
_PLACEMENT_ALLOWANCE, _PAD = 12, 10


def _packed_rows(prompt_embeds, image, last_image, height, width, num_frames, references=None):
    """Estimate all streams in the packed sequence before reserving a GPU."""
    latent_frames = (num_frames - LATENTS_PER_CHUNK) // FRAMES_PER_CHUNK * LATENTS_PER_CHUNK + 2
    patches = (height // 32) * (width // 32)
    rows = latent_frames * patches + (int(image is not None) + int(last_image is not None)) * patches
    shape = getattr(prompt_embeds, "shape", ())
    rows += int(shape[1]) if len(shape) > 1 else 0
    rows += round(num_frames / FPS * 40) * 2  # generated stereo audio
    if references:
        from h3_reference import reference_rows

        rows += reference_rows(references, num_frames)
    return rows


def get_duration(prompt_embeds, text_token_tags, image, last_image, height, width, num_frames, steps, seed, lora="larry",
                 mode="basic", references=None, custom_adapters=None, *a, **k):
    import h3_lora

    height, width, num_frames, steps = int(height), int(width), int(num_frames), int(steps)
    rows = _packed_rows(prompt_embeds, image, last_image, height, width, num_frames, references)
    reference_encode = 0
    if mode == "reference":
        from h3_reference import reference_rows

        extra_rows = reference_rows(references or [], num_frames)
        reference_encode = 15 + 0.001 * extra_rows
    denoise = steps * (_DUR_B * rows + _DUR_C * rows**2)
    decode = _DECODE_BASE + _DECODE_PER_DEFAULT_CANVAS * (height * width * num_frames) / _DEFAULT_CANVAS_PIXELS
    # Both pack and lazy merge after the transformer reaches CUDA; CPU startup timings do not apply.
    switch = h3_lora.switch_time_allowance(
        getattr(PIPE, "transformer", None), custom_adapters,
        merge_device="cuda" if PLACEMENT in ("pack", "lazy") else "cpu",
    )
    booked = max(60, int(denoise + decode + reference_encode) + _PLACEMENT_ALLOWANCE + _PAD + switch)
    print(f"[gen] GPU booking {booked}s · adapter allowance {switch}s · placement {PLACEMENT}", flush=True)
    return booked


@spaces.GPU(duration=get_duration, size=GPU_SIZE)
def _generate(prompt_embeds, text_token_tags, image, last_image, height, width, num_frames, steps, seed, lora="larry",
              mode="basic", references=None, custom_adapters=None):
    # One shared transformer: a switch must not race another request's denoising loop.
    with _MODEL_LOCK:
        return _generate_locked(prompt_embeds, text_token_tags, image, last_image, height, width, num_frames, steps, seed,
                                lora, mode, references, custom_adapters)


def _generate_locked(prompt_embeds, text_token_tags, image, last_image, height, width, num_frames, steps, seed, lora="larry",
                     mode="basic", references=None, custom_adapters=None):
    """The only thing on GPU time: the packed-sequence denoise loop and the two decoders.
    Only generated outputs and small scalar timing data come back: a `@spaces.GPU` return crosses a process
    boundary, while the full `PipelineState` still holds packed latents, rotary grids and row indices on the card.
    """
    from contextlib import nullcontext

    import torch

    import h3_lora

    worker_started = time.perf_counter()

    def synchronized_time():
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    placed = synchronized_time()
    if PLACEMENT == "lazy":
        # Merge on the destination GPU, before moving the two VAEs there.
        PIPE.transformer.to("cuda", non_blocking=True)
    placement_seconds = synchronized_time() - placed
    switched = time.perf_counter()
    # Rebuild the requested LoRA from the original base in place (a no-op when the state already matches).
    # The live parameter storage stays stable, including for compiled AoTI blocks.
    if custom_adapters is None:
        active_lora = h3_lora.set_active(PIPE.transformer, lora)
    else:
        active_lora = h3_lora.set_active(PIPE.transformer, lora, custom_adapters=custom_adapters)
    switch_seconds = synchronized_time() - switched

    placed = time.perf_counter()
    if PLACEMENT in ("lazy", "pack"):
        # Enqueue both VAEs before a single synchronization, instead of waiting on every parameter copy.
        PIPE.vae.to("cuda", non_blocking=True)
        PIPE.audio_vae.to("cuda", non_blocking=True)
    placement_seconds += synchronized_time() - placed

    pipeline_started = time.perf_counter()
    inputs = dict(
        prompt_embeds=prompt_embeds.to("cuda"),
        text_token_tags=text_token_tags,
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=int(steps),
        generator=torch.Generator("cpu").manual_seed(int(seed)),
    )
    if mode == "reference":
        from h3_reference import build_references

        if REF_PIPE is None:
            raise RuntimeError("The reference workflow is not ready")
        pipeline = REF_PIPE
        inputs.update(references=build_references(references), output_type="np")
    else:
        pipeline = PIPE
        inputs.update(image=image, last_image=last_image)
    sampling = nullcontext()
    if active_lora == "dmad":
        from h3_dmad import dmad_sampling

        sampling = dmad_sampling(pipeline, inputs["generator"])
    with sampling:
        state = pipeline(**inputs)
    pipeline_seconds = synchronized_time() - pipeline_started
    frames, audio, sampling_rate = state.get("videos")[0], state.get("audio")[0].cpu(), state.get("sampling_rate")
    timesteps = state.get("timesteps")
    timings = {"lora_seconds": switch_seconds, "placement_seconds": placement_seconds,
               "pipeline_seconds": pipeline_seconds, "worker_seconds": time.perf_counter() - worker_started,
               "denoise_iterations": len(timesteps) if timesteps is not None else None}
    return frames, audio, sampling_rate, active_lora, timings


def _fit_keyframe(image_path, current_canvas):
    """Fit an upright RGB copy to the selected canvas, without overwriting the user's upload."""
    from PIL import Image, ImageOps
    from h3_reference import MAX_FILE_BYTES, MAX_IMAGE_PIXELS

    if os.path.getsize(image_path) > MAX_FILE_BYTES:
        raise ValueError("Each keyframe must be at most 128 MiB")
    height, width = CANVASES[current_canvas]
    with Image.open(image_path) as source:
        if source.width * source.height > MAX_IMAGE_PIXELS:
            raise ValueError("Keyframes must contain at most 40 million pixels")
        img = ImageOps.fit(ImageOps.exif_transpose(source).convert("RGB"), (width, height), Image.Resampling.LANCZOS)
    with tempfile.NamedTemporaryFile(prefix="h3-keyframe-", suffix=".png", delete=False) as handle:
        path = handle.name
    try:
        img.save(path)
    except Exception:
        os.unlink(path)
        raise
    return path, current_canvas


def _uploaded_path(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return value["path"]
    return getattr(value, "path", value)


def _validate_request(prompt, mode, canvas, duration, steps, seed):
    import math

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Enter a prompt, including when using reference media")
    if mode not in ("basic", "reference"):
        raise ValueError("mode must be basic or reference")
    if canvas not in CANVASES:
        raise ValueError("Choose a supported canvas")
    try:
        duration, steps, seed = float(duration), float(steps), float(seed)
    except (TypeError, ValueError) as error:
        raise ValueError("Duration, steps and seed must be numbers") from error
    if not math.isfinite(duration) or not MIN_UI_DURATION <= duration <= MAX_UI_DURATION:
        raise ValueError("Duration must be between 2 and 14 seconds")
    if not math.isfinite(steps) or not steps.is_integer() or not 2 <= steps <= 40:
        raise ValueError("Steps must be an integer between 2 and 40")
    if not math.isfinite(seed) or not seed.is_integer() or not 0 <= seed <= 2**53 - 1:
        raise ValueError("Seed must be a non-negative safe integer")
    return duration, int(steps), int(seed)


def _resolve_lora(lora, use_lora) -> str:
    """An explicit LoRA wins; an empty value preserves the legacy `use_lora` mapping to `larry` / `off`."""
    if not lora:
        return "larry" if use_lora else "off"
    if lora not in ("larry", "larry_v4", "lightx", "dmad", "off"):
        raise ValueError("lora must be one of: larry, larry_v4, lightx, dmad, off")
    return lora


def _default_turbo() -> str:
    """Prefer the premerged startup adapter; still enable acceleration if startup was explicitly off."""
    state = getattr(getattr(PIPE, "transformer", None), "_lora_state", None)
    if not state:
        return "off"
    if state["active"] in state["sets"]:
        return state["active"]
    return next((name for name in ("larry_v4", "larry", "lightx", "dmad") if name in state["sets"]), "off")


def generate(prompt, image_path=None, last_image_path=None, canvas=DEFAULT_CANVAS, duration=5, steps=6, seed=42,
             upsample=False, use_lora=True, lora="", ip_token=None, mode="basic", reference_images=None,
             reference_videos=None, reference_audios=None, custom_loras="[]"):
    """One request. `upsample`/`use_lora` keep their defaults so a positional API client that predates them is unaffected."""
    if LOAD_ERROR:
        raise Exception(LOAD_ERROR)
    if PIPE is None:
        raise Exception("The denoiser is still loading.")
    duration, steps, seed = _validate_request(prompt, mode, canvas, duration, steps, seed)
    from PIL import Image
    import h3_custom_lora
    import h3_reference
    from diffusers.utils import encode_video

    lora = (_default_turbo() if use_lora else "off") if mode == "reference" and not lora else _resolve_lora(lora, use_lora)
    first, last = _uploaded_path(image_path), _uploaded_path(last_image_path)
    references = None
    num_frames = snap_frames(duration)
    if mode == "reference":
        if REF_PIPE is None:
            raise RuntimeError("The reference workflow is not ready")
        if first or last:
            raise ValueError("First/last keyframes belong to Basic mode; add them as reference images instead")
        references = h3_reference.grouped_references(reference_images, reference_audios, reference_videos)
        num_frames = h3_reference.resolve_num_frames(references, num_frames)
    elif reference_images or reference_audios or reference_videos:
        raise ValueError("Switch to Reference mode to use reference media")
    # Hub requests, downloads and format checks happen outside GPU time. An empty stack explicitly clears it.
    prepared = h3_custom_lora.prepare_adapters(custom_loras, PIPE.transformer)

    temporary = []
    try:
        if first:
            first, _ = _fit_keyframe(first, canvas)
            temporary.append(first)
        if last:
            last, _ = _fit_keyframe(last, canvas)
            temporary.append(last)

        conditioned = time.time()
        prompt_embeds, text_token_tags, metadata, plan = encode_remote(
            prompt, first, last, canvas, num_frames, rewrite_prompt=upsample, ip_token=ip_token, references=references
        )
        condition_seconds = time.time() - conditioned
        height, width, resolved_frames = (int(metadata[key]) for key in ("height", "width", "num_frames"))
        if (height, width) != CANVASES[canvas] or resolved_frames != num_frames:
            raise RuntimeError("The conditioner returned a different canvas or duration; please retry")
        from h3_aoti import MAX_SEQUENCE_ROWS

        rows = _packed_rows(prompt_embeds, first, last, height, width, num_frames, references)
        if rows > MAX_SEQUENCE_ROWS:
            raise ValueError(
                f"This request needs about {rows:,} sequence rows; the limit is {MAX_SEQUENCE_ROWS:,}. "
                "Reduce reference count, output duration or resolution."
            )
        refined = plan.get("refined_prompt") or ""

        def keyframe(path):
            if not path:
                return None
            with Image.open(path) as image:
                return image.convert("RGB")

        started = time.time()
        frames, audio, sampling_rate, active_lora, timings = _generate(
            prompt_embeds, text_token_tags, keyframe(first), keyframe(last), height, width, num_frames,
            steps, seed, lora, mode, references, prepared
        )
        generate_seconds = time.time() - started
    finally:
        for path in temporary:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"h3-{uuid.uuid4().hex}.mp4")
    encode_video(frames, fps=FPS, output_path=path, audio=audio, audio_sample_rate=sampling_rate)

    report = (
        f"{width}x{height} · {num_frames} frames ({num_frames / FPS:.3f} s) · {int(steps)} steps · "
        f"conditioner {condition_seconds:.0f}s ({plan['num_text_tokens']} tokens"
        f"{', upsampled' if refined else ''}) · "
        f"GPU request {generate_seconds:.0f}s (LoRA {timings['lora_seconds']:.1f}s, "
        f"placement {timings['placement_seconds']:.1f}s, "
        f"media encode + denoise + decode {timings['pipeline_seconds']:.1f}s, "
        f"queue/startup/transfer {max(0, generate_seconds - timings['worker_seconds']):.1f}s) · "
        f"turbo LoRA {active_lora} · seed {int(seed)}"
    )
    if timings.get("denoise_iterations") is not None:
        report += f" · {timings['denoise_iterations']} denoise iterations ({int(steps)} requested schedule points)"
    if references:
        report += " · experimental shared-weight references: " + ", ".join(
            " / ".join(entry["labels"]) + " " + entry["name"] for entry in references
        )
    if prepared:
        report += " · custom LoRAs: " + ", ".join(f"{spec['label']} × {spec['scale']:g}" for spec in prepared)
    print(f"[gen] {report}", flush=True)
    return FileData(path=path), report, refined



# ======================================================================
# Server mode: Gradio's API engine (queue, SSE, concurrency, ZeroGPU,
# gradio_client) under a fully custom studio frontend (index.html).
# ======================================================================
app = Server(title="MiniMax-H3 Studio")


@app.api(name="generate")
def _generate_api(prompt: str, image_path: FileData | None = None, last_image_path: FileData | None = None,
                  canvas: str = DEFAULT_CANVAS, duration: float = 5, steps: int = 6, seed: float = 42,
                  upsample: bool = False, use_lora: bool = True, lora: str = "", mode: str = "basic",
                  reference_images: list[FileData] | None = None, reference_videos: list[FileData] | None = None,
                  reference_audios: list[FileData] | None = None, custom_loras: str = "[]",
                  request: Request = None) -> tuple[FileData, str, str]:
    """Generate a video with a synchronized soundtrack. Returns (video, report, refined prompt).
    `lora` selects the turbo LoRA: `larry`, `larry_v4`, `lightx`, `dmad`, or `off`. Empty `lora` keeps the legacy Basic
    `use_lora` mapping, or selects the startup Turbo in Reference mode. `/studio-config` lists UI defaults.
    DMAD uses its own sampler: 4 steps means 4 denoising iterations; 8 or 12 steps can also be tried.
    """
    # `request` is injected by the event system, not an API input; its x-ip-token bills the conditioner to the caller.
    ip_token = request.headers.get("x-ip-token") if request is not None else None
    return generate(prompt, image_path, last_image_path, canvas, duration, steps, seed, upsample, use_lora, lora,
                    ip_token=ip_token, mode=mode, reference_images=reference_images, reference_videos=reference_videos,
                    reference_audios=reference_audios, custom_loras=custom_loras)


@app.api(name="inspect_lora")
def inspect_lora(source: str, filename: str = "", revision: str = "") -> dict:
    """List safetensors files in a Hugging Face model repo; does not download the weights."""
    from h3_custom_lora import inspect_source

    return inspect_source(source, filename, revision or None)


@app.api(name="reference_plan")
def reference_plan(reference_images: list[FileData] | None = None, reference_videos: list[FileData] | None = None,
                   reference_audios: list[FileData] | None = None) -> dict:
    """Inspect uploads and reference tags without booking a GPU."""
    from h3_reference import grouped_references

    refs = grouped_references(reference_images, reference_audios, reference_videos)
    return {"references": [{key: value for key, value in entry.items() if key != "path"} for entry in refs],
            "order": "images, audio, videos", "experimental": True}


@app.get("/status")
def studio_status():
    """Polled by the frontend: is the denoiser ready, and the human-readable status line."""
    return {"ready": PIPE is not None and LOAD_ERROR is None, "status": status()}


# NB: not `/config` — Gradio's own client-discovery route lives there and shadowing it breaks `@gradio/client`.
@app.get("/studio-config")
def studio_config():
    """The canvas table and slider ranges, so the frontend never hardcodes a label the backend would reject."""
    import h3_custom_lora
    import h3_reference

    state = getattr(PIPE.transformer, "_lora_state", None) if PIPE is not None else None
    sets = state["sets"] if state else {}
    loras = {
        **{name: {"label": spec["display_name"], "source": spec["label"], "steps": spec["steps"],
                  **({"sampler": spec["sampler"]} if "sampler" in spec else {})}
           for name, spec in sets.items()},
        "off": {"label": "Off (base model)", "steps": 28},
    }
    default_lora = _default_turbo()
    common = {"min_duration": MIN_UI_DURATION, "max_duration": MAX_UI_DURATION,
              "default_canvas": DEFAULT_CANVAS, "loras": loras}
    return {
        "canvases": list(CANVASES),
        "default_canvas": DEFAULT_CANVAS,
        "min_duration": MIN_UI_DURATION,
        "max_duration": MAX_UI_DURATION,
        "loras": loras,
        "default_lora": default_lora,
        "modes": [{"id": "basic", "label": "Text / keyframes"},
                  {"id": "reference", "label": "Multimodal references", "experimental": True}],
        "mode_settings": {
            "basic": {**common, "default_lora": default_lora, "default_steps": loras[default_lora]["steps"]},
            "reference": {**common, "default_lora": default_lora, "default_steps": loras[default_lora]["steps"]},
        },
        "capabilities": {
            "reference": {"enabled": REF_PIPE is not None, "experimental": True,
                          "reason": "Reference workflow is still loading" if REF_PIPE is None else "",
                          "notice": "Uses the current model weights. Reference generation quality is experimental.",
                          "max_images": 9, "max_videos": 3, "max_audios": 3,
                          "max_total": h3_reference.MAX_REFERENCES,
                          "max_file_mb": h3_reference.MAX_FILE_BYTES // 1024**2,
                          "max_total_mb": h3_reference.MAX_TOTAL_BYTES // 1024**2},
            "custom_loras": {"enabled": True},
        },
        "custom_lora_limits": {
            "max_count": h3_custom_lora.MAX_ADAPTERS, "min_strength": -2, "max_strength": 2,
            "max_file_mb": h3_custom_lora.MAX_FILE_BYTES // 1024**2,
            "max_total_mb": h3_custom_lora.MAX_STACK_BYTES // 1024**2,
        },
    }


@app.get("/", response_class=HTMLResponse)
def homepage():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"), encoding="utf-8") as f:
        return f.read()


import ncii_guard

ncii_guard.start()
load_models()

if __name__ == "__main__":
    # allowed_paths: the /gradio_api/file= route only serves whitelisted directories.
    app.launch(show_error=True, allowed_paths=[OUTPUT_DIR], server_name="0.0.0.0", server_port=7860)
