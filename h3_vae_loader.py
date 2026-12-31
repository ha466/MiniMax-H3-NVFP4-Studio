"""FP16 Video VAE and FP32 Audio VAE loaders for MiniMax-H3 NVFP4 deployments."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from h3_compat import env_bool as _env_bool
from h3_runtime import (
    HardwareProfile,
    empty_weights_context as _meta_init_context,
    resolve_nvfp4_file,
)

DEFAULT_VIDEO_VAE_CONFIG: dict[str, Any] = {
    "in_channels": 3,
    "out_channels": 3,
    "latent_channels": 24,
    "block_out_channels": [128, 256, 256, 512, 512, 1024],
    "layers_per_block": 2,
    "spatial_downsample_factors": [2, 2, 2, 2, 1, 1],
    "temporal_downsample_factors": [1, 2, 2, 1, 1, 1],
    "norm_num_groups": 32,
    "norm_eps": 1e-06,
    "spatial_padding_mode": "reflect",
    "decoder_num_layers": 36,
    "decoder_num_attention_heads": 32,
    "decoder_attention_head_dim": 64,
    "decoder_num_register_tokens": 4,
    "decoder_ffn_mult": 4,
    "decoder_rope_theta": 100.0,
    "decoder_rope_dim_ratio": 0.75,
    "decoder_norm_eps": 1e-05,
    "clip_length": 17,
    "token_drop": 3,
    "latents_mean": (
        0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
        -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
        -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
        -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
        -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
        -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
    ),
    "latents_std": (
        1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
        1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
        0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
        0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
        2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
        3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
    ),
}

DEFAULT_AUDIO_VAE_CONFIG: dict[str, Any] = {
    "encoder_dim": 64,
    "encoder_rates": [2, 4, 4, 5, 5],
    "latent_dim": 2048,
    "latent_channels": 32,
    "decoder_dim": 1024,
    "decoder_rates": [5, 5, 2, 2, 2, 2, 2],
    "decoder_kernel_sizes": [9, 9, 4, 4, 4, 4, 4],
    "num_attention_heads": 8,
    "resblock_kernel_sizes": [3, 7, 11],
    "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    "sampling_rate": 32000,
    "latents_mean": [
        -0.020211687488382354, 0.3876466479950502, -0.04398279799186767, -0.28591514936373,
        0.08179686214561671, -0.35782641352446604, 0.040623809960919084, -0.01552534501956604,
        -0.223362481667332, 0.1821006842509091, 0.2941778783780663, -0.07901167601970885,
        -0.056815072777201, -0.3699028221860095, -0.31616315591624855, 0.5905951377425391,
        -0.052139568068853864, 0.013673160263486295, -0.03691647864630577, 0.09732660653298163,
        -0.3394662328788498, -0.30685677538541667, -0.24504598907458763, -0.034698524462007344,
        0.02868032184767538, -0.21217779266454084, -0.1678263169941987, 0.3221287889040614,
        -0.1223055851554907, 0.4356604928128464, -0.0502599202236253, 0.3979258376211797,
    ],
    "latents_std": [
        1.6895524230479284, 2.76263727217653, 1.7945344281264435, 1.6801681847309828,
        1.6390226546605453, 2.7788298348882177, 1.7659090095747236, 1.6199757612137327,
        2.6336525640336896, 1.8539356672817833, 2.5056497896915633, 1.811019237886178,
        1.9579657790720237, 1.6685498243529284, 1.4922469314453364, 3.298670198067373,
        1.9491804496832168, 1.8720003270431442, 1.8334080103291832, 1.6488070416529093,
        1.6176957696319716, 1.9131449234774398, 1.5695245398428617, 1.6943659940415912,
        1.8318420762504692, 1.5540637421583379, 1.9344930328968526, 1.599198216109855,
        1.718045989838149, 1.6307219190837705, 1.8661226051202384, 1.5613768203168363,
    ],
}

_VIDEO_VAE_SKIP_KEYS = frozenset({"decoder.mask_token", "latents_mean", "latents_std"})
_AUDIO_VAE_SKIP_KEYS = frozenset({"latents_mean", "latents_std"})


def _load_json_config(
    config_dir: str | os.PathLike[str] | None,
    subfolder: str,
    defaults: dict[str, Any],
) -> dict[str, Any]:
    cfg = dict(defaults)
    if config_dir is None:
        return cfg
    base = Path(config_dir)
    candidates = (base / subfolder / "config.json", base / "config.json")
    for path in candidates:
        if path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg.update({k: v for k, v in loaded.items() if not k.startswith("_")})
            break
    return cfg


def _resolve_weights_path(repo_id: str, filename: str, safetensors_path: str | None) -> str:
    if safetensors_path is not None:
        return str(safetensors_path)
    return resolve_nvfp4_file(repo_id, filename)


def _rename_video_vae_key(source_key: str) -> str:
    target_key = source_key
    if target_key.startswith("encoder.down."):
        level, rest = target_key.removeprefix("encoder.down.").split(".", 1)
        rest = rest.replace("block.", "resnets.", 1).replace("nin_shortcut.", "conv_shortcut.", 1)
        rest = rest.replace("downsample.", "downsamplers.0.", 1)
        target_key = f"encoder.down_blocks.{level}.{rest}"
    target_key = target_key.replace("decoder.x_embedder.", "decoder.proj_in.")
    target_key = target_key.replace(".attn.to_out.", ".attn.to_out.0.")
    target_key = target_key.replace(".ff.w1.", ".ff.net.0.proj.")
    target_key = target_key.replace(".ff.w2.", ".ff.net.2.")
    return target_key


def convert_video_vae_key(
    source_key: str,
    tensor: torch.Tensor,
    config: dict[str, Any],
) -> list[tuple[str, torch.Tensor]]:
    """Convert one checkpoint Video VAE key/tensor into Diffusers `AutoencoderKLMiniMaxH3` layout."""
    if source_key in _VIDEO_VAE_SKIP_KEYS:
        return []

    if ".attn.to_qkv." in source_key:
        heads = int(config["decoder_num_attention_heads"])
        head_dim = int(config["decoder_attention_head_dim"])
        expected_rows = heads * 3 * head_dim
        if tensor.shape[0] != expected_rows:
            raise ValueError(
                f"Fused video VAE QKV tensor {source_key!r} has {tensor.shape[0]} rows, expected {expected_rows}"
            )
        grouped = tensor.reshape(heads, 3 * head_dim, *tensor.shape[1:])
        query, key, value = grouped.split(head_dim, dim=1)
        prefix, suffix = source_key.split(".attn.to_qkv.", 1)
        return [
            (f"{prefix}.attn.to_q.{suffix}", query.reshape(heads * head_dim, *tensor.shape[1:]).contiguous()),
            (f"{prefix}.attn.to_k.{suffix}", key.reshape(heads * head_dim, *tensor.shape[1:]).contiguous()),
            (f"{prefix}.attn.to_v.{suffix}", value.reshape(heads * head_dim, *tensor.shape[1:]).contiguous()),
        ]

    target_key = _rename_video_vae_key(source_key)
    if ".ff.w1." in source_key:
        gate, up = tensor.chunk(2, dim=0)
        return [(target_key, torch.cat((up, gate), dim=0).contiguous())]

    return [(target_key, tensor)]


def _video_target_dtype(target_key: str) -> torch.dtype:
    if target_key.startswith(("encoder.", "quant_conv.")):
        return torch.float32
    if target_key.startswith("decoder.transformer_blocks.") and (
        ".norm1." in target_key or ".norm2." in target_key
    ):
        # ViT block forward calls `self.norm{1,2}(hidden_states.float())`.
        return torch.float32
    return torch.float16


def _should_stream_decode_to_cpu(
    device: torch.device,
    profile: HardwareProfile | None,
    override: bool | None,
) -> bool:
    if override is not None:
        return bool(override)
    env_val = _env_bool("H3_VAE_CPU_STREAM")
    if env_val is not None:
        return env_val
    if device.type != "cuda":
        return False
    if profile is None:
        return False
    # Check per-GPU VRAM so dual-GPU cards (e.g. 2x T4 = 29 GiB total, 14.56 GiB each)
    # still stream decoded video chunks directly to CPU RAM.
    per_gpu_vram = profile.total_vram_gib / max(1, len(profile.devices))
    return per_gpu_vram <= 26.0


def _patch_video_vae_methods(vae: nn.Module, *, stream_to_cpu: bool) -> None:
    vae._stream_decode_to_cpu = bool(stream_to_cpu)

    if hasattr(vae, "encode") and not getattr(vae, "_h3_encode_patched", False):
        orig_encode = vae.encode

        def _safe_encode(x: torch.Tensor, *args: Any, **kwargs: Any):
            if hasattr(vae, "quant_conv") and hasattr(vae.quant_conv, "weight"):
                target_dtype = vae.quant_conv.weight.dtype
                if x.dtype != target_dtype:
                    x = x.to(dtype=target_dtype)
            return orig_encode(x, *args, **kwargs)

        vae.encode = _safe_encode
        vae._h3_encode_patched = True

    if hasattr(vae, "_decode") and not getattr(vae, "_h3_decode_patched", False):
        orig_internal_decode = vae._decode

        def _streamed_internal_decode(z: torch.Tensor) -> torch.Tensor:
            if not getattr(vae, "_stream_decode_to_cpu", False):
                return orig_internal_decode(z)

            if z.shape[2] == 1:
                clip = vae._decode_clip(z)
                return clip[:, :, vae.frame_pre_padding :].detach().cpu()

            tokens_chunk_size = vae.tokens_chunk_size
            token_drop = vae.config.token_drop
            temporal_ratio = vae.temporal_compression_ratio
            chunk_num_frames = tokens_chunk_size * temporal_ratio

            num_tokens = z.shape[2] + token_drop
            pad_tokens = (-num_tokens) % tokens_chunk_size
            num_chunks = (num_tokens + pad_tokens) // tokens_chunk_size - int(token_drop > 0)
            if num_chunks <= 0:
                return orig_internal_decode(z).detach().cpu()

            if pad_tokens > 0:
                z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

            pad_frames = 0
            if pad_tokens > 0:
                intra_tail = vae.config.clip_length % temporal_ratio
                num_tokens_before_pad = z.shape[2] - pad_tokens
                pad_frames = sum(
                    intra_tail if intra_tail and (num_tokens_before_pad + k) % tokens_chunk_size == 0 else temporal_ratio
                    for k in range(pad_tokens)
                )

            c0 = chunk_num_frames - vae.frame_pre_padding
            c1 = max(0, vae.token_overlap * temporal_ratio - vae.frame_pre_padding) if token_drop > 0 else 0
            expected_total = num_chunks * c0 + c1
            can_preallocate = token_drop < tokens_chunk_size and expected_total > pad_frames

            out_cpu: torch.Tensor | None = None
            cursor = 0
            cpu_chunks: list[torch.Tensor] = []

            def _emit(chunk: torch.Tensor) -> None:
                nonlocal out_cpu, cursor
                cpu_chunk = chunk.detach().to("cpu")
                if not can_preallocate:
                    cpu_chunks.append(cpu_chunk)
                    return
                expected_final = expected_total - pad_frames
                if out_cpu is None:
                    out_cpu = torch.empty(
                        (cpu_chunk.shape[0], cpu_chunk.shape[1], expected_final, cpu_chunk.shape[3], cpu_chunk.shape[4]),
                        device="cpu",
                        dtype=cpu_chunk.dtype,
                    )
                avail = min(int(cpu_chunk.shape[2]), expected_final - cursor)
                if avail > 0:
                    out_cpu[:, :, cursor : cursor + avail].copy_(cpu_chunk[:, :, :avail])
                    cursor += avail

            overlap = None
            for i in range(num_chunks):
                start = i * tokens_chunk_size
                clip = vae._decode_clip(z[:, :, start : start + tokens_chunk_size + vae.token_overlap])
                for j in range(int(token_drop > 0) + 1):
                    frame_start = j * chunk_num_frames
                    chunk = clip[:, :, frame_start : frame_start + chunk_num_frames]
                    chunk = chunk[:, :, vae.frame_pre_padding :]
                    if j == 0:
                        if overlap is not None:
                            chunk = vae._blend(overlap, chunk, vae.frame_overlap, dim=-3)
                        _emit(chunk)
                    else:
                        overlap = chunk.clone() if chunk.shape[2] > 0 else None
                del clip
            if overlap is not None:
                _emit(overlap)
                del overlap

            if can_preallocate and out_cpu is not None:
                return out_cpu if cursor == expected_total - pad_frames else out_cpu[:, :, :cursor]
            if not cpu_chunks:
                return orig_internal_decode(z).detach().cpu()
            dec = torch.cat(cpu_chunks, dim=2)
            if pad_frames > 0:
                dec = dec[:, :, :-pad_frames]
            return dec

        vae._decode = _streamed_internal_decode
        vae._h3_decode_patched = True

    if hasattr(vae, "decode") and not getattr(vae, "_h3_public_decode_patched", False):
        orig_decode = vae.decode

        def _dtype_safe_decode(z: torch.Tensor, *args: Any, **kwargs: Any):
            if hasattr(vae, "post_quant_conv") and hasattr(vae.post_quant_conv, "weight"):
                target_dtype = vae.post_quant_conv.weight.dtype
                if z.dtype != target_dtype:
                    z = z.to(dtype=target_dtype)
            return orig_decode(z, *args, **kwargs)

        vae.decode = _dtype_safe_decode
        vae._h3_public_decode_patched = True


def _materialize_video_rope(vae: nn.Module, device: torch.device) -> None:
    rope = getattr(getattr(vae, "decoder", None), "rope", None)
    if rope is None or not hasattr(rope, "inv_freq"):
        return
    if rope.inv_freq.device.type == "meta":
        rope_len = max(1, int(rope.inv_freq.shape[0]))
        theta = float(getattr(vae.config, "decoder_rope_theta", 100.0))
        exponents = torch.arange(rope_len, dtype=torch.float32, device=device) / rope_len
        rope.register_buffer("inv_freq", 1.0 / (theta**exponents), persistent=False)
    else:
        rope.register_buffer("inv_freq", rope.inv_freq.to(device=device, dtype=torch.float32), persistent=False)


def load_video_vae_fp16(
    repo_id: str,
    filename: str = "vae/minimax_h3_video_vae_fp16.safetensors",
    config_dir: str | os.PathLike[str] | None = None,
    device: torch.device | str = "cpu",
    profile: HardwareProfile | None = None,
    *,
    safetensors_path: str | None = None,
    vae_cls: Any = None,
    stream_to_cpu: bool | None = None,
) -> Any:
    """Load FP16 Video VAE with FP32 encoder/quant_conv/norm{1,2}, tiling, and optional CPU chunk streaming."""
    from safetensors import safe_open

    if vae_cls is None:
        from diffusers import AutoencoderKLMiniMaxH3

        vae_cls = AutoencoderKLMiniMaxH3

    dev = torch.device(device)
    path = _resolve_weights_path(repo_id, filename, safetensors_path)
    cfg = _load_json_config(config_dir, "vae", DEFAULT_VIDEO_VAE_CONFIG)

    with safe_open(path, framework="pt", device="cpu") as handle:
        raw_meta = (handle.metadata() or {}).get("minimax_h3_video_vae")
        meta = json.loads(raw_meta) if raw_meta else {}
        if "latents_mean" in meta:
            cfg["latents_mean"] = tuple(float(x) for x in meta["latents_mean"])
        elif "latents_mean" in handle.keys():
            cfg["latents_mean"] = tuple(float(x) for x in handle.get_tensor("latents_mean").tolist())
        if "latents_std" in meta:
            cfg["latents_std"] = tuple(float(x) for x in meta["latents_std"])
        elif "latents_std" in handle.keys():
            cfg["latents_std"] = tuple(float(x) for x in handle.get_tensor("latents_std").tolist())
        if "vae_clip_length" in meta or "clip_length" in meta:
            cfg["clip_length"] = int(meta.get("vae_clip_length", meta.get("clip_length")))
        if "vae_token_drop" in meta or "token_drop" in meta:
            cfg["token_drop"] = int(meta.get("vae_token_drop", meta.get("token_drop")))

        with _meta_init_context():
            vae = vae_cls(**cfg)

        state_dict: dict[str, torch.Tensor] = {}
        for source_key in handle.keys():
            if source_key in _VIDEO_VAE_SKIP_KEYS:
                continue
            tensor = handle.get_tensor(source_key)
            for target_key, converted in convert_video_vae_key(source_key, tensor, cfg):
                state_dict[target_key] = converted.to(device=dev, dtype=_video_target_dtype(target_key))

    vae.load_state_dict(state_dict, strict=True, assign=True)
    _materialize_video_rope(vae, dev)

    if profile is not None and hasattr(vae, "enable_tiling"):
        tile = int(profile.vae_tile_size)
        ratio = int(getattr(vae, "spatial_compression_ratio", 16))
        overlap = min(64, max(ratio, (tile // 4 // ratio) * ratio))
        vae.enable_tiling(
            tile_sample_min_height=tile,
            tile_sample_min_width=tile,
            tile_sample_min_overlap_height=overlap,
            tile_sample_min_overlap_width=overlap,
        )

    _patch_video_vae_methods(
        vae,
        stream_to_cpu=_should_stream_decode_to_cpu(dev, profile, stream_to_cpu),
    )
    vae.requires_grad_(False)
    vae.eval()
    return vae


def _strip_weight_norm(module: nn.Module) -> None:
    for sub in module.modules():
        if hasattr(sub, "weight_g") and hasattr(sub, "weight_v"):
            try:
                torch.nn.utils.remove_weight_norm(sub)
            except ValueError:
                pass
        if torch.nn.utils.parametrize.is_parametrized(sub, "weight"):
            torch.nn.utils.parametrize.remove_parametrizations(sub, "weight", leave_parametrized=True)


def load_audio_vae_fp32(
    repo_id: str,
    filename: str = "vae/minimax_h3_audio_vae_fp32.safetensors",
    config_dir: str | os.PathLike[str] | None = None,
    device: torch.device | str = "cpu",
    *,
    safetensors_path: str | None = None,
    audio_vae_cls: Any = None,
) -> Any:
    """Load weight-norm-folded Audio VAE strictly in `torch.float32`."""
    from safetensors import safe_open

    if audio_vae_cls is None:
        from diffusers import AutoencoderKLMiniMaxH3Audio

        audio_vae_cls = AutoencoderKLMiniMaxH3Audio

    dev = torch.device(device)
    path = _resolve_weights_path(repo_id, filename, safetensors_path)
    cfg = _load_json_config(config_dir, "audio_vae", DEFAULT_AUDIO_VAE_CONFIG)

    with safe_open(path, framework="pt", device="cpu") as handle:
        raw_meta = (handle.metadata() or {}).get("minimax_h3_audio_vae")
        meta = json.loads(raw_meta) if raw_meta else {}
        kwargs = meta.get("kwargs") or {}
        if "encoder_dim" in kwargs:
            cfg["encoder_dim"] = int(kwargs["encoder_dim"])
        if "encoder_rates" in kwargs:
            cfg["encoder_rates"] = [int(r) for r in kwargs["encoder_rates"]]
        if "latent_dim" in kwargs:
            cfg["latent_dim"] = int(kwargs["latent_dim"])
        if "decoder_dim" in kwargs:
            cfg["decoder_dim"] = int(kwargs["decoder_dim"])
        if "decoder_rates" in kwargs:
            rates = [int(r) for r in kwargs["decoder_rates"]]
            cfg["decoder_rates"] = rates
            cfg["decoder_kernel_sizes"] = [2 * r - (r % 2) for r in rates]
        if "latent_channels" in meta or "vae_latent_channels" in kwargs:
            cfg["latent_channels"] = int(meta.get("latent_channels", kwargs.get("vae_latent_channels")))
        if "sample_rate" in meta or "sampling_rate" in meta or "sample_rate" in kwargs:
            cfg["sampling_rate"] = int(meta.get("sampling_rate", meta.get("sample_rate", kwargs.get("sample_rate"))))
        if "latents_mean" in meta:
            cfg["latents_mean"] = [float(x) for x in meta["latents_mean"]]
        elif "latents_mean" in handle.keys():
            cfg["latents_mean"] = [float(x) for x in handle.get_tensor("latents_mean").tolist()]
        if "latents_std" in meta:
            cfg["latents_std"] = [float(x) for x in meta["latents_std"]]
        elif "latents_std" in handle.keys():
            cfg["latents_std"] = [float(x) for x in handle.get_tensor("latents_std").tolist()]

        with _meta_init_context():
            audio_vae = audio_vae_cls(**cfg)
        _strip_weight_norm(audio_vae)

        state_dict = {
            key: handle.get_tensor(key).to(device=dev, dtype=torch.float32)
            for key in handle.keys()
            if key not in _AUDIO_VAE_SKIP_KEYS
        }

    audio_vae.load_state_dict(state_dict, strict=True, assign=True)
    for name, buf in list(audio_vae.named_buffers()):
        if buf.device != dev or (buf.is_floating_point() and buf.dtype != torch.float32):
            parent, _, attr = name.rpartition(".")
            owner = audio_vae.get_submodule(parent) if parent else audio_vae
            owner.register_buffer(attr, buf.to(device=dev, dtype=torch.float32 if buf.is_floating_point() else buf.dtype))
    audio_vae.requires_grad_(False)
    audio_vae.eval()
    return audio_vae


def decode_video_with_device_safety(
    vae: Any,
    latents: torch.Tensor,
    *,
    pixel_mean: tuple[float, ...] | torch.Tensor = (0.485, 0.456, 0.406),
    pixel_std: tuple[float, ...] | torch.Tensor = (0.229, 0.224, 0.225),
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Denormalize latents, decode safely on `device` without autograd, and revert ImageNet scaling on `video.device`."""
    target_dev = torch.device(device) if device is not None else latents.device
    with torch.no_grad():
        latents_mean = torch.as_tensor(vae.config.latents_mean, device=target_dev, dtype=torch.float32).view(1, -1, 1, 1, 1)
        latents_std = torch.as_tensor(vae.config.latents_std, device=target_dev, dtype=torch.float32).view(1, -1, 1, 1, 1)
        z = latents.to(device=target_dev, dtype=torch.float32) * latents_std + latents_mean

        with torch.autocast(device_type=target_dev.type, dtype=torch.float16, enabled=target_dev.type == "cuda"):
            video = vae.decode(z, return_dict=False)[0]

        out_dev = video.device
        p_mean = torch.as_tensor(pixel_mean, device=out_dev, dtype=torch.float32).view(1, -1, 1, 1, 1)
        p_std = torch.as_tensor(pixel_std, device=out_dev, dtype=torch.float32).view(1, -1, 1, 1, 1)
        return (video.float() * p_std + p_mean).clamp(0.0, 1.0)


def decode_video_latents(
    vae: Any,
    latents: torch.Tensor,
    pixel_mean: tuple[float, ...] | torch.Tensor = (0.485, 0.456, 0.406),
    pixel_std: tuple[float, ...] | torch.Tensor = (0.229, 0.224, 0.225),
    video_processor: Any = None,
    output_type: str = "np",
    device: torch.device | str | None = None,
) -> Any:
    """Decode normalized video latents with CPU-streaming device safety and optional `VideoProcessor`."""
    video = decode_video_with_device_safety(
        vae, latents, pixel_mean=pixel_mean, pixel_std=pixel_std, device=device
    )
    if video_processor is not None:
        return video_processor.postprocess_video(video, output_type=output_type)
    return video
