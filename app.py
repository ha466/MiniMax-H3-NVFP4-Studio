"""MiniMax-H3 `t2va` / `fl2va` / `ref2va`, NVFP4 multi-GPU / CPU-offload & split deployment."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
import tempfile
import threading
import time
import traceback
import uuid
from functools import cache

from fastapi.responses import HTMLResponse
from gradio import Request, Server
from gradio.data_classes import FileData

from h3_compat import gpu_task, should_enable_ncii_guard

MODEL_REPO = os.environ.get("H3_MODEL_REPO", "MiniMaxAI/MiniMax-H3")
NVFP4_REPO = os.environ.get("H3_NVFP4_REPO", "lilcheaty/MiniMax-H3-NVFP4")
ENGINE = os.environ.get("H3_ENGINE", "nvfp4").lower()
CONDITIONER_MODE = os.environ.get("H3_CONDITIONER_MODE", "auto").lower()
CONDITIONER_SPACE = os.environ.get("H3_CONDITIONER", "multimodalart/qwen3vl-conditioner")
# `pack` places the transformer at startup, `lazy` moves everything on the first GPU call, `offload` hands placement to
# `ComponentsManager.enable_auto_cpu_offload`. Used by `H3_ENGINE=bf16`.
PLACEMENT = os.environ.get("H3_PLACEMENT", "pack").lower()
# cuDNN's fused attention is the default backend for SM >= 8.0 in `bf16` mode; NVFP4 uses `PROFILE.attention_backend`.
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
COND_PIPE = None
MANAGER = None
STAGE_MANAGER = None
PROFILE = None
CONFIG_DIR: str | None = None
LOAD_ERROR: str | None = None
LOADED_IN: float | None = None
LORA_STATUS: str | None = None
_NVFP4_SHAPE_STUB = None
_MODEL_LOCK = threading.RLock()
_CONDITION_CACHE: OrderedDict = OrderedDict()
_CONDITION_CACHE_LOCK = threading.RLock()
_CONDITION_CACHE_MAX_ENTRIES = 4
_CONDITION_CACHE_MAX_BYTES = 40 * 1024**2
_TRUTHY = frozenset({"1", "t", "true", "yes", "on"})


def _is_truthy(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in _TRUTHY


def _configured_nvfp4_loras() -> dict[str, dict]:
    """Return Turbo LoRA metadata from environment config without reading checkpoint weights."""
    from h3_lora_nvfp4 import configured_loras

    return configured_loras()


def _get_nvfp4_shape_stub():
    """Return a weightless `H3NVFP4Transformer` skeleton for custom LoRA shape validation."""
    global _NVFP4_SHAPE_STUB
    if _NVFP4_SHAPE_STUB is None:
        from h3_nvfp4 import H3NVFP4Transformer

        _NVFP4_SHAPE_STUB = H3NVFP4Transformer()
    return _NVFP4_SHAPE_STUB


def status() -> str:
    if LOAD_ERROR:
        return LOAD_ERROR
    if PIPE is None:
        if _is_truthy("H3_LAZY_LOAD"):
            return f"Lazy-load enabled (`{NVFP4_REPO}`) — waiting for first status or generation call."
        if ENGINE == "nvfp4":
            return f"Loading `{NVFP4_REPO}` (4-bit NVFP4 stack, 34.03 GB). Watch the logs."
        return f"Loading `{MODEL_REPO}` (transformer + VAEs, 77.3 GB). Watch the Space logs."

    if STAGE_MANAGER is not None and PROFILE is not None:
        import h3_runtime

        dit_repo, _dit_file, dit_quant = h3_runtime.resolve_dit_source(PROFILE, "basic", nvfp4_repo=NVFP4_REPO)
        quant_desc = f"Q8 FP8-scaled (`{dit_repo}`)" if dit_quant == "fp8" else f"Q4 NVFP4 (`{dit_repo}`)"
        cond_desc = "local Qwen3-VL NVFP4-AWQ" if CONDITIONER_MODE != "remote" else f"remote `{CONDITIONER_SPACE}`"
        return (
            f"Ready · {quant_desc} · {h3_runtime.format_profile_summary(PROFILE)} · "
            f"{LORA_STATUS or 'no LoRA'} · loaded in {LOADED_IN:.0f}s · conditioner {cond_desc}"
        )

    import h3_aoti

    return (
        f"Ready · transformer **bfloat16** + VAEs **float32**, unquantized · placement `{PLACEMENT}` · attention `{ATTENTION}` · "
        f"{h3_aoti.status(PIPE.transformer)} · {LORA_STATUS or 'no LoRA'} · loaded in {LOADED_IN:.0f}s · "
        f"conditioner `{CONDITIONER_SPACE}`"
    )


def _load_nvfp4_models(started: float) -> None:
    global PIPE, REF_PIPE, COND_PIPE, STAGE_MANAGER, PROFILE, CONFIG_DIR, LOADED_IN, LORA_STATUS

    import torch
    from diffusers import MiniMaxH3Scheduler
    from diffusers.image_processor import VaeImageProcessor
    from diffusers.video_processor import VideoProcessor

    import h3_lora
    import h3_runtime
    from h3_reference import build_shared_reference_pipeline
    from h3_split_blocks import MiniMaxH3ConditionerBlocks, MiniMaxH3GeneratorBlocks

    profile = h3_runtime.detect_hardware_profile()
    include_text_encoder = CONDITIONER_MODE != "remote"
    config_dir = h3_runtime.ensure_config_snapshot(MODEL_REPO, include_text_encoder=include_text_encoder)

    try:
        scheduler = MiniMaxH3Scheduler.from_config(config_dir, subfolder="scheduler")
    except Exception:
        scheduler = MiniMaxH3Scheduler(shift=12.0)
    try:
        audio_scheduler = MiniMaxH3Scheduler.from_config(config_dir, subfolder="audio_scheduler")
    except Exception:
        audio_scheduler = MiniMaxH3Scheduler(shift=3.0)

    image_processor = VaeImageProcessor(vae_scale_factor=16)
    video_processor = VideoProcessor(vae_scale_factor=16, do_normalize=False)

    pipe = MiniMaxH3GeneratorBlocks().init_pipeline(config_dir)
    pipe.update_components(
        scheduler=scheduler,
        audio_scheduler=audio_scheduler,
        image_processor=image_processor,
        video_processor=video_processor,
    )
    pipe._h3_nvfp4_lazy = True
    pipe._h3_configured_loras = _configured_nvfp4_loras()

    reference_pipe = build_shared_reference_pipeline(pipe, MODEL_REPO, config_dir=config_dir, allow_lazy=True)
    cond_pipe = MiniMaxH3ConditionerBlocks().init_pipeline(config_dir) if include_text_encoder else None
    if cond_pipe is not None:
        cond_pipe.update_components(image_processor=image_processor)

    def _load_conditioner():
        from h3_local_conditioner import load_local_conditioner

        return load_local_conditioner(NVFP4_REPO, config_dir=config_dir, profile=profile)

    def _load_dit(mode_name: str, requested_lora: str | None = None):
        from h3_nvfp4 import load_nvfp4_transformer

        dit_repo, filename, dit_quant = h3_runtime.resolve_dit_source(profile, mode_name, nvfp4_repo=NVFP4_REPO)
        print(f"[quant] loading {mode_name} DiT as {dit_quant.upper()} from {dit_repo}/{filename}", flush=True)
        dit = load_nvfp4_transformer(dit_repo, profile, filename=filename)
        if requested_lora is not None:
            h3_lora.apply_lora(dit, requested_lora=requested_lora)
        elif profile.keep_dit_resident:
            h3_lora.apply_lora(dit, lazy=_is_truthy("H3_LAZY_LORA"))
        if profile.keep_dit_resident:
            if mode_name == "basic":
                pipe.update_components(transformer=dit)
            else:
                reference_pipe.update_components(transformer_ref=dit)
        return dit

    def _load_video_vae():
        from h3_vae_loader import load_video_vae_fp16

        target_dev = profile.devices[0] if profile.devices else torch.device("cpu")
        return load_video_vae_fp16(NVFP4_REPO, config_dir=config_dir, device=target_dev, profile=profile)

    def _load_audio_vae():
        from h3_vae_loader import load_audio_vae_fp32

        target_dev = profile.devices[0] if profile.devices else torch.device("cpu")
        return load_audio_vae_fp32(NVFP4_REPO, config_dir=config_dir, device=target_dev)

    stage_manager = h3_runtime.StageSwapManager(
        profile,
        load_conditioner_fn=_load_conditioner,
        load_dit_fn=_load_dit,
        load_video_vae_fn=_load_video_vae,
        load_audio_vae_fn=_load_audio_vae,
    )

    lazy_mode = _is_truthy("H3_LAZY_LOAD")
    prefetch_enabled = os.environ.get("H3_PREFETCH", "1").strip().lower() not in ("0", "false", "no", "off")
    if prefetch_enabled and not lazy_mode:
        dit_repo, dit_file, dit_quant = h3_runtime.resolve_dit_source(profile, "basic", nvfp4_repo=NVFP4_REPO)
        print(
            f"[quant] selected {dit_quant.upper()} DiT for {profile.total_vram_gib:.1f} GiB VRAM "
            f"(H3_QUANT={os.environ.get('H3_QUANT', 'auto')})",
            flush=True,
        )
        prefetch_targets = [
            (dit_repo, dit_file),
            (NVFP4_REPO, "vae/minimax_h3_video_vae_fp16.safetensors"),
            (NVFP4_REPO, "vae/minimax_h3_audio_vae_fp32.safetensors"),
        ]
        if include_text_encoder:
            prefetch_targets.append((NVFP4_REPO, "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"))
        if _is_truthy("H3_PRELOAD_REF2VA"):
            ref_repo, ref_file, _ = h3_runtime.resolve_dit_source(profile, "reference", nvfp4_repo=NVFP4_REPO)
            prefetch_targets.append((ref_repo, ref_file))
        for repo_id, fname in prefetch_targets:
            print(f"[nvfp4] prefetching {repo_id}/{fname} ...", flush=True)
            h3_runtime.resolve_nvfp4_file(repo_id, fname)

    lora_status = None
    if not lazy_mode and profile.keep_dit_resident:
        dit = stage_manager.acquire_dit("basic")
        stage_manager.acquire_vaes_for_decode()
        if profile.keep_conditioner_resident and include_text_encoder:
            stage_manager.acquire_conditioner()
        lora_status = getattr(dit, "_lora_state", {}).get("status")
        if lora_status:
            print(f"[nvfp4] {lora_status}", flush=True)
    elif pipe._h3_configured_loras:
        lora_names = ", ".join(f"`{k}`" for k in pipe._h3_configured_loras)
        lora_status = (
            f"LoRAs configured (activation-space, lazy): {lora_names} · "
            f"default `{h3_lora.DEFAULT_LORA if h3_lora.DEFAULT_LORA in pipe._h3_configured_loras else next(iter(pipe._h3_configured_loras))}`"
        )

    PROFILE = profile
    CONFIG_DIR = config_dir
    STAGE_MANAGER = stage_manager
    PIPE = pipe
    REF_PIPE = reference_pipe
    COND_PIPE = cond_pipe
    LORA_STATUS = lora_status
    LOADED_IN = time.time() - started
    print(f"[nvfp4] ready in {LOADED_IN:.0f}s · {h3_runtime.format_profile_summary(profile)}", flush=True)


def load_models() -> str | None:
    """Load the runtime models at startup (NVFP4 4-bit staged by default, or `H3_ENGINE=bf16` fallback)."""
    global PIPE, REF_PIPE, MANAGER, LOAD_ERROR, LOADED_IN, LORA_STATUS

    with _MODEL_LOCK:
        if PIPE is not None or LOAD_ERROR is not None:
            return LOAD_ERROR

        started = time.time()
        try:
            lower_duration_floor()
            if ENGINE == "nvfp4":
                _load_nvfp4_models(started)
                return LOAD_ERROR

            import torch
            from diffusers import ComponentsManager

            from h3_split_blocks import MiniMaxH3GeneratorBlocks

            manager = ComponentsManager()
            blocks = MiniMaxH3GeneratorBlocks()
            print(f"[gen] loading {[c.name for c in blocks.expected_components]} from {MODEL_REPO} ...", flush=True)
            pipe = blocks.init_pipeline(MODEL_REPO, components_manager=manager, collection="h3")
            pipe.load_components(dtype=torch.bfloat16)

            import h3_lora

            LORA_STATUS = h3_lora.apply_lora(pipe.transformer)
            if LORA_STATUS:
                print(f"[gen] {LORA_STATUS}", flush=True)

            pipe.vae.set_attention_backend("native")
            pipe.audio_vae.set_attention_backend("native")
            pipe.transformer.set_attention_backend(ATTENTION)

            import h3_aoti

            h3_aoti.maybe_load(pipe.transformer)

            from h3_reference import build_shared_reference_pipeline

            reference_pipe = build_shared_reference_pipeline(pipe, MODEL_REPO)

            if PLACEMENT == "pack":
                pipe.transformer.to("cuda")

            if PLACEMENT == "offload":
                manager.enable_auto_cpu_offload(device="cuda")
                _arm_decode_hooks(pipe)

            PIPE, REF_PIPE, MANAGER = pipe, reference_pipe, manager
            LOADED_IN = time.time() - started
            print(f"[gen] ready in {LOADED_IN:.0f}s", flush=True)
        except Exception as error:
            traceback.print_exc()
            target_repo = NVFP4_REPO if ENGINE == "nvfp4" else MODEL_REPO
            LOAD_ERROR = (
                f"**Loading `{target_repo}` failed** after {time.time() - started:.0f}s: "
                f"`{type(error).__name__}: {error}`"
            )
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


def _file_digest(path: str | None) -> str:
    if not path:
        return ""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_entry_bytes(prompt_embeds, text_token_tags) -> int:
    total = 0
    for tensor in (prompt_embeds, text_token_tags):
        if hasattr(tensor, "numel") and hasattr(tensor, "element_size"):
            total += int(tensor.numel()) * int(tensor.element_size())
    return total


def _encode_with_cache(
    prompt, first, last, canvas, num_frames, *, upsample=False, ip_token=None, references=None
):
    """Condition locally or remotely with bounded CPU LRU caching (< 40 MiB, max 4 entries)."""
    mode = "reference" if references is not None else "basic"
    ref_sig = tuple((r["kind"], r["path"], r.get("size")) for r in references) if references else ()
    cache_key = (
        mode,
        prompt,
        _file_digest(first),
        _file_digest(last),
        canvas,
        int(num_frames),
        bool(upsample),
        ref_sig,
    )
    with _CONDITION_CACHE_LOCK:
        cached = _CONDITION_CACHE.get(cache_key)
        if cached is not None:
            _CONDITION_CACHE.move_to_end(cache_key)
            return cached

    cond_mode = globals().get("CONDITIONER_MODE", "auto")
    stage_manager = globals().get("STAGE_MANAGER")
    if upsample or cond_mode == "remote" or stage_manager is None:
        try:
            result = encode_remote(
                prompt, first, last, canvas, num_frames, rewrite_prompt=upsample, ip_token=ip_token, references=references
            )
        except Exception as error:
            if upsample:
                raise RuntimeError(
                    f"Prompt upsampling requires the remote conditioner Space (`{CONDITIONER_SPACE}`), which failed "
                    f"({type(error).__name__}: {error}). Set `upsample=False` to run offline with local Qwen3-VL."
                ) from error
            raise
    else:
        from h3_split_blocks import run_local_conditioner

        lock = globals().get("_MODEL_LOCK")
        if lock is not None:
            with lock:
                result = run_local_conditioner(
                    globals().get("COND_PIPE"),
                    stage_manager,
                    prompt,
                    first,
                    last,
                    CANVASES[canvas],
                    num_frames,
                    references=references,
                )
        else:
            result = run_local_conditioner(
                globals().get("COND_PIPE"),
                stage_manager,
                prompt,
                first,
                last,
                CANVASES[canvas],
                num_frames,
                references=references,
            )

    prompt_embeds, text_token_tags, metadata, plan = result
    if hasattr(prompt_embeds, "detach"):
        prompt_embeds = prompt_embeds.detach().cpu()
    if hasattr(text_token_tags, "detach"):
        text_token_tags = text_token_tags.detach().cpu()
    entry = (prompt_embeds, text_token_tags, metadata, plan)
    entry_bytes = _cache_entry_bytes(prompt_embeds, text_token_tags)
    if entry_bytes <= _CONDITION_CACHE_MAX_BYTES:
        with _CONDITION_CACHE_LOCK:
            while _CONDITION_CACHE and (
                len(_CONDITION_CACHE) >= _CONDITION_CACHE_MAX_ENTRIES
                or sum(_cache_entry_bytes(v[0], v[1]) for v in _CONDITION_CACHE.values()) + entry_bytes
                > _CONDITION_CACHE_MAX_BYTES
            ):
                _CONDITION_CACHE.popitem(last=False)
            _CONDITION_CACHE[cache_key] = entry
    return entry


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
    transformer = getattr(PIPE, "transformer", None)
    if transformer is None and globals().get("STAGE_MANAGER") is not None:
        transformer = _get_nvfp4_shape_stub()
    # Both pack and lazy merge after the transformer reaches CUDA; CPU startup timings do not apply.
    switch = h3_lora.switch_time_allowance(
        transformer, custom_adapters,
        merge_device="cuda" if PLACEMENT in ("pack", "lazy") else "cpu",
    )
    booked = max(60, int(denoise + decode + reference_encode) + _PLACEMENT_ALLOWANCE + _PAD + switch)
    print(f"[gen] GPU booking {booked}s · adapter allowance {switch}s · placement {PLACEMENT}", flush=True)
    return booked


@gpu_task(duration=get_duration, size=GPU_SIZE)
def _generate(prompt_embeds, text_token_tags, image, last_image, height, width, num_frames, steps, seed, lora="larry",
              mode="basic", references=None, custom_adapters=None):
    # One shared transformer: a switch must not race another request's denoising loop.
    with _MODEL_LOCK:
        return _generate_locked(prompt_embeds, text_token_tags, image, last_image, height, width, num_frames, steps, seed,
                                lora, mode, references, custom_adapters)


def _normalize_video_frames_for_mux(frames):
    """Convert `(F, C, H, W)` or `(C, F, H, W)` float tensors from `"pt"` decode into `(F, H, W, 3)` uint8."""
    import torch

    if not isinstance(frames, torch.Tensor):
        return frames
    if frames.ndim == 4:
        if frames.shape[0] in (1, 3, 4) and frames.shape[1] not in (1, 3, 4):
            frames = frames.permute(1, 2, 3, 0)
        elif frames.shape[1] in (1, 3, 4) and frames.shape[-1] not in (1, 3, 4):
            frames = frames.permute(0, 2, 3, 1)
    if frames.is_floating_point():
        frames = (frames.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    return frames.contiguous().cpu()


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
    stage_manager = globals().get("STAGE_MANAGER")

    if stage_manager is not None:
        from h3_split_blocks import run_staged_generation

        generator = torch.Generator("cpu").manual_seed(int(seed))
        inputs = dict(
            prompt_embeds=prompt_embeds,
            text_token_tags=text_token_tags,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=int(steps),
            generator=generator,
            output_type="pt",
        )
        if mode == "reference":
            from h3_reference import build_references

            inputs["references"] = build_references(references)
        else:
            inputs.update(image=image, last_image=last_image)

        sampling_ctx = None
        if lora == "dmad":
            from h3_dmad import dmad_sampling

            sampling_ctx = dmad_sampling

        state = run_staged_generation(
            PIPE,
            globals().get("REF_PIPE"),
            stage_manager,
            mode,
            inputs,
            active_lora=lora,
            custom_adapters=custom_adapters,
            sampling_ctx=sampling_ctx,
        )
        frames = _normalize_video_frames_for_mux(state.get("videos")[0])
        audio = state.get("audio")[0].cpu()
        sampling_rate = state.get("sampling_rate")
        active_lora = state.get("active_lora", lora)
        timesteps = state.get("timesteps")
        inner_timings = state.get("timings") or {}
        timings = {
            "lora_seconds": float(inner_timings.get("lora_seconds", 0.0)),
            "placement_seconds": float(inner_timings.get("placement_seconds", 0.0)),
            "pipeline_seconds": float(inner_timings.get("pipeline_seconds", 0.0)),
            "worker_seconds": time.perf_counter() - worker_started,
            "denoise_iterations": len(timesteps) if timesteps is not None else None,
        }
        return frames, audio, sampling_rate, active_lora, timings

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
    if state:
        available_sets = {**state.get("configured", {}), **state["sets"]}
        if state["active"] in available_sets:
            return state["active"]
        return next((name for name in ("larry_v4", "larry", "lightx", "dmad") if name in available_sets), "off")
    configured = getattr(PIPE, "_h3_configured_loras", None) if PIPE is not None else None
    if not configured:
        return "off"
    default_name = os.environ.get("H3_LORA_DEFAULT", "larry_v4")
    if default_name in configured:
        return default_name
    return next((name for name in ("larry_v4", "larry", "lightx", "dmad") if name in configured), "off")


def generate(prompt, image_path=None, last_image_path=None, canvas=DEFAULT_CANVAS, duration=5, steps=6, seed=42,
             upsample=False, use_lora=True, lora="", ip_token=None, mode="basic", reference_images=None,
             reference_videos=None, reference_audios=None, custom_loras="[]"):
    """One request. `upsample`/`use_lora` keep their defaults so a positional API client that predates them is unaffected."""
    if PIPE is None and LOAD_ERROR is None and os.environ.get("H3_LAZY_LOAD", "").strip().lower() in (
        "1", "t", "true", "yes", "on"
    ):
        loader = globals().get("load_models")
        if callable(loader):
            loader()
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
    stage_manager = globals().get("STAGE_MANAGER")
    lora_target = getattr(PIPE, "transformer", None)
    if lora_target is None and stage_manager is not None:
        lora_target = _get_nvfp4_shape_stub()
    prepared = h3_custom_lora.prepare_adapters(custom_loras, lora_target)

    temporary = []
    try:
        if first:
            first, _ = _fit_keyframe(first, canvas)
            temporary.append(first)
        if last:
            last, _ = _fit_keyframe(last, canvas)
            temporary.append(last)

        conditioned = time.time()
        print(
            f"[gen] conditioning · mode={mode} · {canvas} · {num_frames}f · steps={int(steps)} · "
            f"seed={int(seed)} · lora={lora or 'default'}",
            flush=True,
        )
        if stage_manager is None:
            prompt_embeds, text_token_tags, metadata, plan = encode_remote(
                prompt, first, last, canvas, num_frames, rewrite_prompt=upsample, ip_token=ip_token, references=references
            )
        else:
            prompt_embeds, text_token_tags, metadata, plan = _encode_with_cache(
                prompt, first, last, canvas, num_frames, upsample=upsample, ip_token=ip_token, references=references
            )
        condition_seconds = time.time() - conditioned
        print(f"[gen] conditioned in {condition_seconds:.1f}s ({plan.get('num_text_tokens', '?')} text tokens)", flush=True)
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
        print(f"[gen] denoising + decoding · {rows:,} packed rows · {width}x{height} · {num_frames}f", flush=True)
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
    if PIPE is None and LOAD_ERROR is None and _is_truthy("H3_LAZY_LOAD"):
        load_models()
    return {"ready": PIPE is not None and LOAD_ERROR is None, "status": status()}


# NB: not `/config` — Gradio's own client-discovery route lives there and shadowing it breaks `@gradio/client`.
@app.get("/studio-config")
def studio_config():
    """The canvas table and slider ranges, so the frontend never hardcodes a label the backend would reject."""
    import h3_custom_lora
    import h3_reference

    state = getattr(getattr(PIPE, "transformer", None), "_lora_state", None) if PIPE is not None else None
    if state:
        sets = {**state.get("configured", {}), **state["sets"]}
    elif PIPE is not None:
        sets = getattr(PIPE, "_h3_configured_loras", {}) or {}
    else:
        sets = {}
    loras = {
        **{name: {"label": spec["display_name"], "source": spec["label"], "steps": spec["steps"],
                  **({"sampler": spec["sampler"]} if "sampler" in spec else {})}
           for name, spec in sets.items()},
        "off": {"label": "Off (base model)", "steps": 28},
    }
    default_lora = _default_turbo()
    common = {"min_duration": MIN_UI_DURATION, "max_duration": MAX_UI_DURATION,
              "default_canvas": DEFAULT_CANVAS, "loras": loras}
    payload = {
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
    profile = globals().get("PROFILE")
    if profile is not None:
        payload["hardware"] = {
            "profile": profile.name,
            "devices": [str(d) for d in profile.devices],
            "dtype": str(profile.compute_dtype).removeprefix("torch."),
            "dit_quant": getattr(profile, "dit_quant", "nvfp4"),
            "native_nvfp4": profile.use_native_nvfp4,
            "attention_backend": profile.attention_backend,
            "engine": globals().get("ENGINE", "nvfp4"),
        }
    return payload


@app.get("/", response_class=HTMLResponse)
def homepage():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"), encoding="utf-8") as f:
        return f.read()


if _is_truthy("H3_AGENT_API", "1"):
    from h3_agent_api import register_agent_api

    register_agent_api(
        app,
        generate_fn=lambda **kwargs: generate(**kwargs),
        status_fn=lambda: {"ready": PIPE is not None and LOAD_ERROR is None, "status": status()},
        config_fn=studio_config,
        inspect_lora_fn=inspect_lora,
        canvases=CANVASES,
        default_canvas=DEFAULT_CANVAS,
        min_duration=MIN_UI_DURATION,
        max_duration=MAX_UI_DURATION,
        output_dir_fn=lambda: OUTPUT_DIR,
        model_name_fn=lambda: "minimax-h3-nvfp4" if ENGINE == "nvfp4" else "minimax-h3-bf16",
        share_url_fn=lambda: getattr(app, "share_url", None),
    )

if should_enable_ncii_guard():
    import ncii_guard

    ncii_guard.start()

if not _is_truthy("H3_LAZY_LOAD"):
    load_models()

if __name__ == "__main__":
    # allowed_paths: the /gradio_api/file= route only serves whitelisted directories.
    app.launch(show_error=True, allowed_paths=[OUTPUT_DIR], server_name="0.0.0.0", server_port=7860)
