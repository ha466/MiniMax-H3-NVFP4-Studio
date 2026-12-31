"""The halves of a **split** MiniMax-H3 deployment, for both of its checkpoint partitions.

MiniMax-H3 is 195.9 GiB in bfloat16 and a ZeroGPU Space is evicted at 150 GB of storage, so `MiniMaxH3Blocks` is cut
at its `text_encoder` step: the 62.14 GiB Qwen3-VL runs in the conditioner Space, everything else in a generator
Space, and `prompt_embeds` + `text_token_tags` is the whole wire format between them.

`resize` / `setup` run on **both** sides: they own no pretrained component, and each half needs the canvas and the
prepared keyframes or normalized references. Both conditioner halves also return the resolved `height` / `width` /
`num_frames`, which the generating half pins rather than re-deriving.

Two things the blocks leave to the caller: a keyframe reaches them EXIF-transposed and in RGB, and the `t2va` / `fl2va`
frame count is aligned to `17 * n + 5` before the call, since that arithmetic lives on the denoising side of the cut.
"""

from __future__ import annotations

from contextlib import nullcontext
import inspect
import os
import time
from types import SimpleNamespace
from typing import Any

import torch

from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep
from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3AfterDenoiseStep
from diffusers.modular_pipelines.minimax_h3.encoders import (
    MiniMaxH3Ref2VAReferenceEncoderStep,
    MiniMaxH3Ref2VATextEncoderStep,
    MiniMaxH3TextEncoderStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
    MiniMaxH3AutoKeyframeVaeEncoderStep,
    MiniMaxH3AutoResizeStep,
    MiniMaxH3CoreDenoiseStep,
    MiniMaxH3DecodeStep,
    MiniMaxH3Ref2VACoreDenoiseStep,
    _generation_outputs,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline
from diffusers.modular_pipelines.modular_pipeline import ModularPipeline, SequentialPipelineBlocks
from diffusers.modular_pipelines.modular_pipeline_utils import OutputParam


def _wire_outputs(num_frames: bool = True) -> list[OutputParam]:
    """The wire format of the split. `num_frames` is declared by the `ref2va` half alone, whose setup resolves one."""
    return [
        OutputParam.template("prompt_embeds"),
        OutputParam("text_token_tags", description="The per-row modality tag of every row of `prompt_embeds`."),
        OutputParam("height", type_hint=int, description="Resolved height of the generated video in pixels."),
        OutputParam("width", type_hint=int, description="Resolved width of the generated video in pixels."),
        *(
            [OutputParam("num_frames", type_hint=int, description="Resolved number of frames, of the form 17 * n + 5.")]
            if num_frames
            else []
        ),
    ]


class MiniMaxH3ConditionerBlocks(SequentialPipelineBlocks):
    """The conditioner half of a split MiniMax-H3: the keyframes on the canvas plus the Qwen3-VL read at layer 50."""

    model_name = "minimax-h3"
    block_classes = [MiniMaxH3AutoResizeStep, MiniMaxH3TextEncoderStep]
    block_names = ["resize", "text_encoder"]

    @property
    def description(self):
        return (
            "The conditioner half of a split MiniMax-H3 deployment: puts the keyframes onto the target canvas and "
            "encodes MiniMax-H3's presentation of the request into the `prompt_embeds` / `text_token_tags` pair the "
            "denoising half consumes. The frame count is the caller's to align."
        )

    @property
    def outputs(self):
        return _wire_outputs(num_frames=False)


class MiniMaxH3GeneratorBlocks(SequentialPipelineBlocks):
    """The denoising half of a split MiniMax-H3: `MiniMaxH3Blocks` with its `text_encoder` step removed."""

    model_name = "minimax-h3"
    block_classes = [
        MiniMaxH3AutoResizeStep,
        MiniMaxH3AutoKeyframeVaeEncoderStep,
        MiniMaxH3CoreDenoiseStep,
        MiniMaxH3AfterDenoiseStep,
        MiniMaxH3DecodeStep,
    ]
    block_names = ["resize", "vae_encoder", "denoise", "after_denoise", "decode"]

    @property
    def description(self):
        return (
            "The denoising half of a split MiniMax-H3 deployment: the `t2va` / `fl2va` branch of `MiniMaxH3Blocks` "
            "without its text-encoder step, so `prompt_embeds` and `text_token_tags` come in as inputs and the "
            "62.14 GiB Qwen3-VL conditioner is never loaded here."
        )

    @property
    def outputs(self):
        return _generation_outputs()


class MiniMaxH3Ref2VAConditionerBlocks(SequentialPipelineBlocks):
    """The conditioner half of a split `ref2va`: the resolved plan plus the Qwen3-VL read at its 50th layer.

    Component for component this is `MiniMaxH3ConditionerBlocks`, so one conditioner Space serves both partitions.
    What differs is the presentation: `ref2va` prepends a label per reference and a vision block per image and per
    merged video frame pair, so the references themselves have to reach this half.
    """

    model_name = "minimax-h3"
    block_classes = [MiniMaxH3Ref2VASetupStep, MiniMaxH3Ref2VATextEncoderStep]
    block_names = ["setup", "text_encoder"]

    @property
    def description(self):
        return (
            "The conditioner half of a split MiniMax-H3 `ref2va` deployment: resolves the request plan (canvas, frame "
            "count, references normalized onto MiniMax-H3's own rates and resolutions) and encodes MiniMax-H3's "
            "presentation of it into the `prompt_embeds` / `text_token_tags` pair the denoising half consumes."
        )

    @property
    def outputs(self):
        return _wire_outputs()


class MiniMaxH3Ref2VAGeneratorBlocks(SequentialPipelineBlocks):
    """The denoising half of a split `ref2va`: the `ref2va` branch with its `text_encoder` step removed.

    `reference_encoder` stays here, next to the two autoencoders it runs: its output shapes are where every reference
    block's geometry in the packed layout comes from.
    """

    model_name = "minimax-h3"
    block_classes = [
        MiniMaxH3Ref2VASetupStep,
        MiniMaxH3Ref2VAReferenceEncoderStep,
        MiniMaxH3Ref2VACoreDenoiseStep,
        MiniMaxH3AfterDenoiseStep,
        MiniMaxH3DecodeStep,
    ]
    block_names = ["setup", "reference_encoder", "denoise", "after_denoise", "decode"]

    @property
    def description(self):
        return (
            "The denoising half of a split MiniMax-H3 `ref2va` deployment: the `ref2va` branch of `MiniMaxH3Blocks` "
            "without its text-encoder step, so `prompt_embeds` and `text_token_tags` come in as inputs and the "
            "62.14 GiB Qwen3-VL conditioner is never loaded here. The transformer is the `transformer_ref` partition."
        )

    @property
    def outputs(self):
        return _generation_outputs()


class MiniMaxH3DenoiseStageBlocks(SequentialPipelineBlocks):
    """Denoise + unpack stage blocks without VAEs so `ModularPipeline.device` tracks `transformer`."""

    model_name = "minimax-h3"
    block_classes = [MiniMaxH3CoreDenoiseStep, MiniMaxH3AfterDenoiseStep]
    block_names = ["denoise", "after_denoise"]


class MiniMaxH3Ref2VADenoiseStageBlocks(SequentialPipelineBlocks):
    """Ref2VA denoise + unpack stage blocks without VAEs so `ModularPipeline.device` tracks `transformer_ref`."""

    model_name = "minimax-h3"
    block_classes = [MiniMaxH3Ref2VACoreDenoiseStep, MiniMaxH3AfterDenoiseStep]
    block_names = ["denoise", "after_denoise"]


class H3StagedModularPipeline(MiniMaxH3ModularPipeline):
    """`MiniMaxH3ModularPipeline` resolving `.device` cleanly for buffer-backed NVFP4/quantized modules."""

    @property
    def device(self) -> torch.device:
        for component in self.components.values():
            if not isinstance(component, torch.nn.Module):
                continue
            explicit = getattr(component, "device", None)
            if explicit is not None:
                return torch.device(explicit)
            param = next(component.parameters(), None)
            if param is not None:
                return param.device
            buf = next(component.buffers(), None)
            if buf is not None:
                return buf.device
        return torch.device("cpu")

    @property
    def _execution_device(self) -> torch.device:
        return self.device


def _audio_vae_or_config_stub(audio_vae: Any) -> Any:
    """Supply `audio_vae.config` constants when `need_audio=False` so Diffusers Ref2VA encode skips Audio VAE load."""
    if audio_vae is not None:
        return audio_vae
    from h3_vae_loader import DEFAULT_AUDIO_VAE_CONFIG

    return SimpleNamespace(
        config=SimpleNamespace(
            latents_mean=DEFAULT_AUDIO_VAE_CONFIG["latents_mean"],
            latents_std=DEFAULT_AUDIO_VAE_CONFIG["latents_std"],
            sampling_rate=DEFAULT_AUDIO_VAE_CONFIG["sampling_rate"],
            latent_channels=DEFAULT_AUDIO_VAE_CONFIG["latent_channels"],
        )
    )


def _acquire_dit_for_lora(manager: Any, mode: str, requested_lora: str) -> Any:
    """Acquire `dit` from `manager`, forwarding `requested_lora` when supported."""
    params = inspect.signature(manager.acquire_dit).parameters
    if "requested_lora" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return manager.acquire_dit(mode, requested_lora=requested_lora)
    return manager.acquire_dit(mode)


def _prepare_dit_loras(dit: Any, active_lora: str, custom_adapters: list[dict[str, Any]] | None) -> str:
    """Ensure `dit` has Turbo LoRA state initialized (lazily if possible) and activate the target stack."""
    import h3_lora

    if getattr(dit, "_lora_state", None) is None and getattr(dit, "config", None) is not None:
        from h3_runtime import is_nvfp4_transformer

        if is_nvfp4_transformer(dit):
            h3_lora.apply_lora(dit, requested_lora=active_lora)
        elif active_lora != "off":
            h3_lora.apply_lora(dit)
    return (
        h3_lora.set_active(dit, active_lora)
        if custom_adapters is None
        else h3_lora.set_active(dit, active_lora, custom_adapters=custom_adapters)
    )


def _module_device(module: Any, fallback: torch.device | str = "cpu") -> torch.device:
    if module is None:
        return torch.device(fallback)
    explicit = getattr(module, "device", None)
    if explicit is not None:
        return torch.device(explicit)
    if isinstance(module, torch.nn.Module):
        param = next(module.parameters(), None)
        if param is not None:
            return param.device
        buf = next(module.buffers(), None)
        if buf is not None:
            return buf.device
    return torch.device(fallback)


def _sync_cuda() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def _coerce_pil_image(value: Any):
    if value is None:
        return None
    if isinstance(value, (str, os.PathLike)):
        from PIL import Image, ImageOps

        with Image.open(value) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    return value


def _resolve_references(references: Any) -> list[Any]:
    if not references:
        return []
    first = references[0]
    if isinstance(first, dict):
        from h3_reference import build_references

        return build_references(references)
    return list(references)


def _unpack_conditioner(acquired: Any, cond_pipe: Any) -> tuple[Any, Any, Any]:
    if isinstance(acquired, tuple):
        model = acquired[0]
        tok = acquired[1] if len(acquired) > 1 else getattr(cond_pipe, "tokenizer", None)
        proc = acquired[2] if len(acquired) > 2 else getattr(cond_pipe, "processor", None)
        return model, tok, proc
    return (
        acquired,
        getattr(acquired, "tokenizer", None) or getattr(cond_pipe, "tokenizer", None),
        getattr(acquired, "processor", None) or getattr(cond_pipe, "processor", None),
    )


def _resolve_sampling_ctx(sampling_ctx: Any, pipeline: Any, generator: Any):
    if sampling_ctx is None:
        return nullcontext()
    if callable(sampling_ctx):
        return sampling_ctx(pipeline, generator)
    return sampling_ctx


def _install_dit_step_hooks(dit: Any, total_steps: int, active_lora: str) -> list[Any]:
    """Advance step index for Sol-Attn/step cache and return multi-GPU outputs onto `dit.device`."""
    if hasattr(dit, "begin_request"):
        dit.begin_request(total_steps=int(total_steps), active_lora=active_lora)
    if not isinstance(dit, torch.nn.Module):
        return []

    handles: list[Any] = []
    step_state = {"index": 0}
    dev0 = _module_device(dit)

    def _pre_hook(_module, _args):
        if hasattr(dit, "set_step_context"):
            cache = getattr(dit, "_step_cache", None)
            if cache is None or not getattr(cache, "active", False):
                dit.set_step_context(step_index=step_state["index"])
        step_state["index"] += 1

    def _post_hook(_module, _args, output):
        if len(getattr(dit, "devices", ())) <= 1 and getattr(dit, "split_block", None) is None:
            return output
        if isinstance(output, tuple):
            return tuple(t.to(dev0) if isinstance(t, torch.Tensor) and t.device != dev0 else t for t in output)
        if hasattr(output, "sample") and hasattr(output, "audio_sample"):
            if isinstance(output.sample, torch.Tensor) and output.sample.device != dev0:
                output.sample = output.sample.to(dev0)
            if isinstance(output.audio_sample, torch.Tensor) and output.audio_sample.device != dev0:
                output.audio_sample = output.audio_sample.to(dev0)
        return output

    handles.append(dit.register_forward_pre_hook(_pre_hook))
    handles.append(dit.register_forward_hook(_post_hook))
    return handles


class H3NVFP4Pipeline:
    """Staged NVFP4 orchestration across conditioning, VAE encode, DiT denoise, and VAE decode."""

    def __init__(
        self,
        pipe: Any = None,
        ref_pipe: Any = None,
        manager: Any = None,
        cond_pipe: Any = None,
    ) -> None:
        self.pipe = pipe
        self.ref_pipe = ref_pipe
        self.manager = manager
        self.cond_pipe = cond_pipe

    @staticmethod
    def _build_stage_pipe(blocks: SequentialPipelineBlocks | Any, **components: Any) -> H3StagedModularPipeline:
        stage_pipe = H3StagedModularPipeline(blocks=blocks)
        clean = {k: v for k, v in components.items() if v is not None}
        if clean:
            stage_pipe.update_components(**clean)
        return stage_pipe

    def encode_conditioner(
        self,
        prompt: str,
        first_image: Any,
        last_image: Any,
        canvas_hw: tuple[int, int],
        num_frames: int,
        references: list[Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, str], dict[str, Any]]:
        """Run Phase 1 conditioning on local Qwen3-VL and return CPU embeddings + metadata."""
        if self.manager is None:
            raise RuntimeError("StageSwapManager is required for local conditioning")
        height, width = int(canvas_hw[0]), int(canvas_hw[1])
        acquired = self.manager.acquire_conditioner()
        model, tokenizer, processor = _unpack_conditioner(acquired, self.cond_pipe)
        stage_pipe = None
        decoded_refs = None
        try:
            if isinstance(self.cond_pipe, ModularPipeline) or (
                self.cond_pipe is None and (references is not None or not hasattr(model, "encode_prompt"))
            ):
                img_proc = getattr(self.cond_pipe, "image_processor", None)
                if img_proc is None:
                    from diffusers.image_processor import VaeImageProcessor

                    img_proc = VaeImageProcessor(vae_scale_factor=16)
                blocks = MiniMaxH3Ref2VAConditionerBlocks() if references is not None else MiniMaxH3ConditionerBlocks()
                stage_pipe = self._build_stage_pipe(
                    blocks,
                    text_encoder=model,
                    tokenizer=tokenizer,
                    processor=processor,
                    image_processor=img_proc,
                )
                if references is None:
                    state = stage_pipe(
                        prompt=prompt,
                        image=_coerce_pil_image(first_image),
                        last_image=_coerce_pil_image(last_image),
                        height=height,
                        width=width,
                    )
                    resolved_frames = int(num_frames)
                else:
                    decoded_refs = _resolve_references(references)
                    state = stage_pipe(
                        prompt=prompt,
                        references=decoded_refs,
                        height=height,
                        width=width,
                        num_frames=int(num_frames),
                    )
                    resolved_frames = int(state.get("num_frames") or num_frames)
                prompt_embeds = state.get("prompt_embeds").detach().cpu()
                text_token_tags = state.get("text_token_tags").detach().cpu()
                resolved_h = int(state.get("height") or height)
                resolved_w = int(state.get("width") or width)
            elif hasattr(self.cond_pipe, "__call__") and not hasattr(model, "encode_prompt"):
                state = self.cond_pipe(
                    prompt=prompt,
                    image=_coerce_pil_image(first_image),
                    last_image=_coerce_pil_image(last_image),
                    height=height,
                    width=width,
                    num_frames=int(num_frames),
                    references=references,
                    text_encoder=model,
                    tokenizer=tokenizer,
                    processor=processor,
                )
                prompt_embeds = state.get("prompt_embeds").detach().cpu()
                text_token_tags = state.get("text_token_tags").detach().cpu()
                resolved_h = int(state.get("height") or height)
                resolved_w = int(state.get("width") or width)
                resolved_frames = int(state.get("num_frames") or num_frames)
            else:
                if references is not None:
                    raise RuntimeError("Reference local conditioning requires ModularPipeline blocks")
                keyframes = [img for img in (_coerce_pil_image(first_image), _coerce_pil_image(last_image)) if img is not None]
                prompt_embeds, text_token_tags = model.encode_prompt(
                    prompt,
                    processor=processor,
                    tokenizer=tokenizer,
                    keyframes=keyframes or None,
                    device="cpu",
                )
                prompt_embeds = prompt_embeds.detach().cpu()
                text_token_tags = text_token_tags.detach().cpu()
                resolved_h, resolved_w, resolved_frames = height, width, int(num_frames)
        finally:
            if stage_pipe is not None:
                stage_pipe.update_components(text_encoder=None, tokenizer=None, processor=None, image_processor=None)
            del decoded_refs
            self.manager.release_conditioner()

        metadata = {"height": str(resolved_h), "width": str(resolved_w), "num_frames": str(resolved_frames)}
        plan = {"num_text_tokens": int(text_token_tags.shape[0]), "refined_prompt": ""}
        return prompt_embeds, text_token_tags, metadata, plan

    def _decode_outputs(
        self,
        latents: torch.Tensor,
        audio_latents: torch.Tensor,
        active_pipe: Any,
        output_type: str,
    ) -> tuple[Any, torch.Tensor, int]:
        from h3_vae_loader import decode_video_latents

        if self.manager is None:
            raise RuntimeError("StageSwapManager is required for staged decode")
        video_vae, audio_vae = self.manager.acquire_vaes_for_decode()
        try:
            profile = getattr(self.manager, "profile", None)
            per_gpu_vram = (
                profile.total_vram_gib / max(1, len(profile.devices))
                if profile is not None and profile.total_vram_gib > 0
                else 999.0
            )
            low_vram = per_gpu_vram <= 26.0
            v_dev = _module_device(video_vae, fallback=latents.device)
            a_dev_target = _module_device(audio_vae, fallback=audio_latents.device)

            if low_vram and v_dev.type == "cuda":
                # Keep only the active Video VAE decoder on GPU 0 during video decode.
                if hasattr(audio_vae, "to"):
                    audio_vae.to("cpu")
                for unused_attr in ("encoder", "quant_conv"):
                    sub = getattr(video_vae, unused_attr, None)
                    if sub is not None and hasattr(sub, "to"):
                        sub.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            pixel_mean = getattr(active_pipe, "pixel_mean", (0.485, 0.456, 0.406))
            pixel_std = getattr(active_pipe, "pixel_std", (0.229, 0.224, 0.225))
            video_processor = getattr(active_pipe, "video_processor", None)
            with torch.no_grad():
                videos = decode_video_latents(
                    video_vae,
                    latents,
                    pixel_mean=pixel_mean,
                    pixel_std=pixel_std,
                    video_processor=video_processor,
                    output_type=output_type,
                    device=v_dev,
                )

                if low_vram and v_dev.type == "cuda":
                    if hasattr(video_vae, "to"):
                        video_vae.to("cpu")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if hasattr(audio_vae, "to"):
                        audio_vae.to(a_dev_target)

                a_dev = _module_device(audio_vae, fallback=audio_latents.device)
                a_cfg = getattr(audio_vae, "config", None)
                a_mean = torch.as_tensor(a_cfg.latents_mean, device=a_dev, dtype=torch.float32).view(1, -1, 1)
                a_std = torch.as_tensor(a_cfg.latents_std, device=a_dev, dtype=torch.float32).view(1, -1, 1)
                a_lat = audio_latents.to(device=a_dev, dtype=torch.float32) * a_std + a_mean
                with torch.autocast(device_type=a_dev.type, enabled=False):
                    decoded_audio = audio_vae.decode(a_lat, return_dict=False)[0]
                audio = decoded_audio.float().permute(1, 0, 2).cpu()
            sampling_rate = int(getattr(a_cfg, "sampling_rate", getattr(active_pipe, "audio_sampling_rate", 32000)))
            return videos, audio, sampling_rate
        finally:
            self.manager.release_vaes()

    def run(
        self,
        mode: str,
        inputs: dict[str, Any],
        *,
        active_lora: str = "off",
        custom_adapters: list[dict[str, Any]] | None = None,
        sampling_ctx: Any = None,
    ) -> dict[str, Any]:
        """Run staged NVFP4 generation across before_encode -> vae_encoder -> denoise -> decode."""
        if mode not in ("basic", "reference"):
            raise ValueError(f"Unsupported generation mode: {mode!r}")
        if self.manager is None:
            raise RuntimeError("StageSwapManager is required for staged generation")

        active_pipe = self.ref_pipe if mode == "reference" else self.pipe
        if active_pipe is None:
            raise RuntimeError("The reference workflow is not ready" if mode == "reference" else "The pipeline is not ready")

        req = dict(inputs)
        output_type = str(req.pop("output_type", "pt"))
        steps = int(req["num_inference_steps"])
        generator = req.get("generator")
        use_modular = isinstance(active_pipe, ModularPipeline)

        lora_seconds = 0.0
        placement_seconds = 0.0
        pipeline_started = time.perf_counter()

        if use_modular:
            img_proc = getattr(active_pipe, "image_processor", None)
            if mode == "basic":
                image = _coerce_pil_image(req.get("image"))
                last_image = _coerce_pil_image(req.get("last_image"))
                keyframes = None
                keyframe_anchors: tuple[str, ...] = ()
                height = req.get("height")
                width = req.get("width")
                if image is not None or last_image is not None:
                    before_pipe = self._build_stage_pipe(MiniMaxH3AutoResizeStep(), image_processor=img_proc)
                    before_state = before_pipe(image=image, last_image=last_image, height=height, width=width)
                    keyframes = before_state.get("keyframes")
                    keyframe_anchors = tuple(before_state.get("keyframe_anchors") or ())
                    height = before_state.get("height", height)
                    width = before_state.get("width", width)

                condition_latents = None
                if keyframes:
                    t_place = _sync_cuda()
                    video_vae, _ = self.manager.acquire_vaes_for_encode(need_audio=False)
                    placement_seconds += _sync_cuda() - t_place
                    enc_pipe = self._build_stage_pipe(MiniMaxH3AutoKeyframeVaeEncoderStep(), vae=video_vae)
                    enc_state = None
                    try:
                        enc_state = enc_pipe(image=image, last_image=last_image, keyframes=keyframes)
                        condition_latents = enc_state.get("condition_latents")
                    finally:
                        enc_pipe.update_components(vae=None)
                        enc_state = None
                        enc_pipe = None
                        video_vae = None
                        t_rel = _sync_cuda()
                        self.manager.release_vaes_for_encode()
                        placement_seconds += _sync_cuda() - t_rel

                denoise_kwargs: dict[str, Any] = {
                    "prompt_embeds": req["prompt_embeds"],
                    "text_token_tags": req["text_token_tags"],
                    "height": height,
                    "width": width,
                    "num_frames": int(req["num_frames"]),
                    "keyframe_anchors": keyframe_anchors,
                    "generator": generator,
                    "condition_latents": condition_latents,
                    "num_inference_steps": steps,
                }
                denoise_blocks = MiniMaxH3DenoiseStageBlocks()
                dit_key = "transformer"
            else:
                decoded_refs = _resolve_references(req.get("references"))
                before_pipe = self._build_stage_pipe(MiniMaxH3Ref2VASetupStep(), image_processor=img_proc)
                before_state = before_pipe(
                    references=decoded_refs,
                    height=req.get("height"),
                    width=req.get("width"),
                    num_frames=int(req["num_frames"]),
                )
                normalized_refs = before_state.get("normalized_references")
                height = before_state.get("height")
                width = before_state.get("width")
                num_frames = int(before_state.get("num_frames"))
                del decoded_refs

                need_audio = any(getattr(r, "has_audio", False) for r in normalized_refs)
                t_place = _sync_cuda()
                video_vae, audio_vae = self.manager.acquire_vaes_for_encode(need_audio=need_audio)
                placement_seconds += _sync_cuda() - t_place
                enc_pipe = self._build_stage_pipe(
                    MiniMaxH3Ref2VAReferenceEncoderStep(),
                    vae=video_vae,
                    audio_vae=_audio_vae_or_config_stub(audio_vae),
                )
                enc_state = None
                try:
                    enc_state = enc_pipe(normalized_references=normalized_refs)
                    condition_latents = enc_state.get("condition_latents")
                    audio_condition_latents = enc_state.get("audio_condition_latents")
                finally:
                    enc_pipe.update_components(vae=None, audio_vae=None)
                    enc_state = None
                    enc_pipe = None
                    video_vae = None
                    audio_vae = None
                    t_rel = _sync_cuda()
                    self.manager.release_vaes_for_encode()
                    placement_seconds += _sync_cuda() - t_rel

                denoise_kwargs = {
                    "prompt_embeds": req["prompt_embeds"],
                    "text_token_tags": req["text_token_tags"],
                    "normalized_references": normalized_refs,
                    "condition_latents": condition_latents,
                    "audio_condition_latents": audio_condition_latents,
                    "height": height,
                    "width": width,
                    "num_frames": num_frames,
                    "generator": generator,
                    "num_inference_steps": steps,
                }
                denoise_blocks = MiniMaxH3Ref2VADenoiseStageBlocks()
                dit_key = "transformer_ref"

            for opt in ("latents", "audio_latents", "attention_kwargs"):
                if opt in req and req[opt] is not None:
                    denoise_kwargs[opt] = req[opt]

            t_place = _sync_cuda()
            dit = _acquire_dit_for_lora(self.manager, mode, active_lora)
            placement_seconds += _sync_cuda() - t_place

            t_lora = _sync_cuda()
            resolved_lora = _prepare_dit_loras(dit, active_lora, custom_adapters)
            lora_seconds = _sync_cuda() - t_lora

            denoise_pipe = self._build_stage_pipe(
                denoise_blocks,
                scheduler=getattr(active_pipe, "scheduler", None),
                audio_scheduler=getattr(active_pipe, "audio_scheduler", None),
                **{dit_key: dit},
            )
            hook_handles = _install_dit_step_hooks(dit, steps, resolved_lora)
            d_state = None
            try:
                with torch.no_grad(), _resolve_sampling_ctx(sampling_ctx, denoise_pipe, generator):
                    d_state = denoise_pipe(**denoise_kwargs)
                latents = d_state.get("latents").detach().cpu()
                audio_latents = d_state.get("audio_latents").detach().cpu()
                timesteps = d_state.get("timesteps")
            finally:
                for handle in hook_handles:
                    handle.remove()
                denoise_pipe.update_components(**{dit_key: None, "scheduler": None, "audio_scheduler": None})
                # Drop local refs before `release_dit()` so GC + `empty_cache()` actually free GPU VRAM
                # before the Video VAE decode allocates on cuda:0 (fixes Kaggle 2xT4 decode OOM).
                d_state = None
                denoise_pipe = None
                dit = None
                t_rel = _sync_cuda()
                self.manager.release_dit()
                placement_seconds += _sync_cuda() - t_rel

            t_place = _sync_cuda()
            videos, audio, sampling_rate = self._decode_outputs(latents, audio_latents, active_pipe, output_type)
            pipeline_seconds = time.perf_counter() - pipeline_started
            return {
                "videos": videos,
                "audio": audio,
                "sampling_rate": sampling_rate,
                "timesteps": timesteps,
                "active_lora": resolved_lora,
                "timings": {
                    "lora_seconds": lora_seconds,
                    "placement_seconds": placement_seconds,
                    "pipeline_seconds": pipeline_seconds,
                },
            }

        # Fake / unit-test non-ModularPipeline fallback preserving exact StageSwapManager lifecycle.
        has_cond_media = (
            req.get("image") is not None or req.get("last_image") is not None
            if mode == "basic"
            else bool(req.get("references"))
        )
        if has_cond_media:
            need_audio = False
            if mode == "reference":
                refs = req.get("references") or []
                need_audio = any(
                    bool(r.get("has_audio", r.get("kind") == "audio"))
                    if isinstance(r, dict)
                    else bool(getattr(r, "has_audio", getattr(r, "kind", None) == "audio"))
                    for r in refs
                )
            t_place = _sync_cuda()
            self.manager.acquire_vaes_for_encode(need_audio=need_audio)
            placement_seconds += _sync_cuda() - t_place
            try:
                if hasattr(active_pipe, "vae_encoder"):
                    req.update(active_pipe.vae_encoder(**req) or {})
            finally:
                t_rel = _sync_cuda()
                self.manager.release_vaes_for_encode()
                placement_seconds += _sync_cuda() - t_rel

        t_place = _sync_cuda()
        dit = _acquire_dit_for_lora(self.manager, mode, active_lora)
        placement_seconds += _sync_cuda() - t_place

        t_lora = _sync_cuda()
        resolved_lora = _prepare_dit_loras(dit, active_lora, custom_adapters)
        lora_seconds = _sync_cuda() - t_lora

        if mode == "basic":
            active_pipe.transformer = dit
        else:
            active_pipe.transformer_ref = dit
        hook_handles = _install_dit_step_hooks(dit, steps, resolved_lora)
        try:
            with _resolve_sampling_ctx(sampling_ctx, active_pipe, generator):
                out = active_pipe(**req)
        finally:
            for handle in hook_handles:
                handle.remove()
            t_rel = _sync_cuda()
            self.manager.release_dit()
            placement_seconds += _sync_cuda() - t_rel

        if "videos" in out and "audio" in out:
            pipeline_seconds = time.perf_counter() - pipeline_started
            return {
                "videos": out["videos"],
                "audio": out["audio"],
                "sampling_rate": out.get("sampling_rate", 32000),
                "timesteps": out.get("timesteps"),
                "active_lora": resolved_lora,
                "timings": {
                    "lora_seconds": lora_seconds,
                    "placement_seconds": placement_seconds,
                    "pipeline_seconds": pipeline_seconds,
                },
            }

        videos, audio, sampling_rate = self._decode_outputs(
            out["latents"], out["audio_latents"], active_pipe, output_type
        )
        pipeline_seconds = time.perf_counter() - pipeline_started
        return {
            "videos": videos,
            "audio": audio,
            "sampling_rate": sampling_rate,
            "timesteps": out.get("timesteps"),
            "active_lora": resolved_lora,
            "timings": {
                "lora_seconds": lora_seconds,
                "placement_seconds": placement_seconds,
                "pipeline_seconds": pipeline_seconds,
            },
        }


H3NVFP4PipelineRunner = H3NVFP4Pipeline


def run_local_conditioner(
    cond_pipe: Any,
    manager: Any,
    prompt: str,
    first_image: Any = None,
    last_image: Any = None,
    canvas_hw: tuple[int, int] = (544, 960),
    num_frames: int = 124,
    references: list[Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, str], dict[str, Any]]:
    """Acquire Qwen3-VL via `manager`, run conditioning blocks, and return CPU embeds + metadata."""
    return H3NVFP4Pipeline(cond_pipe=cond_pipe, manager=manager).encode_conditioner(
        prompt, first_image, last_image, canvas_hw, num_frames, references=references
    )


def run_staged_generation(
    pipe: Any,
    ref_pipe: Any,
    manager: Any,
    mode: str,
    inputs: dict[str, Any],
    *,
    active_lora: str = "off",
    custom_adapters: list[dict[str, Any]] | None = None,
    sampling_ctx: Any = None,
) -> dict[str, Any]:
    """Run staged NVFP4 generation across before_encode -> vae_encoder -> denoise -> decode."""
    return H3NVFP4Pipeline(pipe=pipe, ref_pipe=ref_pipe, manager=manager).run(
        mode,
        inputs,
        active_lora=active_lora,
        custom_adapters=custom_adapters,
        sampling_ctx=sampling_ctx,
    )


run_staged_nvfp4_pipeline = run_staged_generation
