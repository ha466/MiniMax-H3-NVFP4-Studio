"""Activation-space multi-GPU LoRA manager for `H3NVFP4Transformer`."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any
import urllib.request

import torch

from h3_compat import env_flag, host_ram_gib
from h3_nvfp4_ops import H3AdaLN, H3Linear
from h3_runtime import resolve_nvfp4_file

EGRID_COMMIT = "a7624b4c00626a8ae7e78860769389d706565190"
EGRID_SHA256 = "30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8"
EGRID_URL = (
    f"https://raw.githubusercontent.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo/{EGRID_COMMIT}/"
    "h3_silu_temb_grid.safetensors"
)
MAX_LORA_RANK = 1024
MAX_CUSTOM_ADAPTERS = 4

_DIRECT_TO_NVFP4 = {
    "video_patch_proj": ("video_patch_proj", False),
    "proj_in": ("video_patch_proj", False),
    "audio_patch_proj": ("audio_patch_proj", False),
    "audio_proj_in": ("audio_patch_proj", False),
    "condition_proj": ("condition_proj", False),
    "context_embedder": ("condition_proj", False),
    "final_layer.video_out": ("final_layer.video_out", False),
    "proj_out": ("final_layer.video_out", False),
    "final_layer.audio_out": ("final_layer.audio_out", False),
    "audio_proj_out": ("final_layer.audio_out", False),
    "final_layer.adaln_proj.linear": ("final_layer.adaln_proj", True),
    "final_layer.adaln_proj": ("final_layer.adaln_proj", True),
    "norm_out.linear": ("final_layer.adaln_proj", True),
}


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_egrid(cache_dir: str | os.PathLike[str] | None = None) -> str:
    """Fetch and SHA-256 verify `h3_silu_temb_grid.safetensors` for AdaLN LoRA branches."""
    env_path = os.environ.get("H3_SILU_TEMB_GRID")
    if env_path and os.path.isfile(env_path):
        return env_path

    directory = Path(cache_dir or tempfile.gettempdir())
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f"h3-silu-temb-{EGRID_SHA256[:12]}.safetensors"
    if dest.is_file() and _file_sha256(dest) == EGRID_SHA256:
        return str(dest)

    fd, tmp_name = tempfile.mkstemp(prefix=".h3-egrid-", suffix=".tmp", dir=str(directory))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out_file, urllib.request.urlopen(EGRID_URL, timeout=60) as resp:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_file.write(chunk)
        digest = _file_sha256(tmp_path)
        if digest != EGRID_SHA256:
            raise ValueError(
                f"SHA-256 mismatch for h3_silu_temb_grid.safetensors: expected {EGRID_SHA256}, got {digest}"
            )
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return str(dest)


def decode_nvfp4_lora(
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, Any] | None = None,
    adapter_config: dict[str, Any] | None = None,
    *,
    default_alpha: float | None = None,
    max_rank: int = MAX_LORA_RANK,
) -> dict[str, Any]:
    """Decode Comfy or Diffusers LoRA tensors into normalized pairs without forcing QKV/SwiGLU transforms."""
    from h3_custom_lora import decode_nvfp4_adapter

    return decode_nvfp4_adapter(
        tensors,
        metadata or {},
        adapter_config or {},
        default_alpha=default_alpha,
        max_rank=max_rank,
    )


def _resolve_target_entry(
    raw_name: str,
    b: torch.Tensor,
    inner_dim: int,
) -> tuple[str, tuple[int, int] | None, torch.Tensor, bool]:
    """Map one Diffusers or Comfy normalized key to `(nvfp4_module_path, out_slice, b_tensor, needs_egrid)`."""
    from h3_custom_lora import _normalize_name

    name = _normalize_name(raw_name.removesuffix(".weight"))
    if name in _DIRECT_TO_NVFP4:
        mod_path, needs_egrid = _DIRECT_TO_NVFP4[name]
        return mod_path, None, b, needs_egrid

    if name.startswith("transformer_blocks."):
        base = "blocks." + name.removeprefix("transformer_blocks.")
    elif name.startswith("token_refiner.refiner_blocks."):
        base = "token_refiner.blocks." + name.removeprefix("token_refiner.refiner_blocks.")
    else:
        base = name

    if base.endswith(".attn.to_q"):
        return base.removesuffix(".attn.to_q") + ".attn.qkv_proj", (0, inner_dim), b, False
    if base.endswith(".attn.to_k"):
        return base.removesuffix(".attn.to_k") + ".attn.qkv_proj", (inner_dim, 2 * inner_dim), b, False
    if base.endswith(".attn.to_v"):
        return base.removesuffix(".attn.to_v") + ".attn.qkv_proj", (2 * inner_dim, 3 * inner_dim), b, False
    if base.endswith(".attn.qkv_proj"):
        return base, None, b, False
    if base.endswith(".attn.to_out.0"):
        return base.removesuffix(".attn.to_out.0") + ".attn.out_proj", None, b, False
    if base.endswith(".attn.out_proj"):
        return base, None, b, False

    if base.endswith(".ff.net.0.proj"):
        # Diffusers SwiGLU stores `[value; gate]` whereas Comfy `H3MLP.fc1` expects `[gate; up]`.
        if b.shape[0] % 2 != 0:
            raise ValueError(f"Diffusers SwiGLU LoRA `{raw_name}` must have an even row count, got {b.shape[0]}")
        half = b.shape[0] // 2
        swapped_b = torch.cat((b[half:], b[:half]), dim=0).contiguous()
        return base.removesuffix(".ff.net.0.proj") + ".mlp.fc1", None, swapped_b, False
    if base.endswith(".mlp.fc1"):
        if b.shape[0] % 2 != 0:
            raise ValueError(f"Comfy SwiGLU LoRA `{raw_name}` must have an even row count, got {b.shape[0]}")
        return base, None, b, False

    if base.endswith(".ff.net.2"):
        return base.removesuffix(".ff.net.2") + ".mlp.fc2", None, b, False
    if base.endswith(".mlp.fc2"):
        return base, None, b, False

    if base.endswith(".adaln_proj.linear") or base.endswith(".adaln_proj"):
        if base.startswith("token_refiner."):
            raise KeyError(f"LoRA target `{raw_name}` not found in the transformer")
        mod_path = base.removesuffix(".linear")
        return mod_path, None, b, True

    return base, None, b, False


def _get_lora_module(transformer: Any, module_path: str) -> H3Linear | H3AdaLN | None:
    try:
        mod = transformer.get_submodule(module_path)
    except AttributeError:
        return None
    if isinstance(mod, (H3Linear, H3AdaLN)):
        return mod
    return None


def _compile_spec_plan(
    spec: dict[str, Any],
    transformer: Any,
    label: str,
) -> tuple[list[tuple[H3Linear | H3AdaLN, torch.Tensor, torch.Tensor, float, tuple[int, int] | None]], bool]:
    spec_scale = float(spec.get("scale", 1.0))
    if not math.isfinite(spec_scale):
        raise ValueError(f"LoRA `{label}` strength must be finite")

    entries = spec.get("entries")
    if entries is None:
        entries = [(key, a, b) for key, (a, b) in spec.get("updates", {}).items()]
    if not entries:
        raise ValueError(f"LoRA `{label}` contains no updates")

    inner_dim = int(transformer.config.num_attention_heads) * int(transformer.config.attention_head_dim)
    target_scales = spec.get("target_scales", {})
    seen_targets: dict[str, set[tuple[int, int] | None]] = {}
    planned: list[tuple[H3Linear | H3AdaLN, torch.Tensor, torch.Tensor, float, tuple[int, int] | None]] = []
    needs_egrid = False

    for raw_key, a, b in entries:
        if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
            raise ValueError(f"LoRA `{label}` target `{raw_key}` must contain tensors")
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] <= 0 or a.shape[0] > MAX_LORA_RANK or a.shape[0] != b.shape[1]:
            raise ValueError(f"LoRA `{label}` invalid matrix shapes for `{raw_key}`: A{tuple(a.shape)} B{tuple(b.shape)}")
        if not a.is_floating_point() or not b.is_floating_point() or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError(f"LoRA `{label}` weights for `{raw_key}` must be finite floating-point tensors")

        rank_scale = float(target_scales.get(raw_key, 1.0))
        eff_scale = spec_scale * rank_scale
        if not math.isfinite(eff_scale):
            raise ValueError(f"LoRA `{label}` alpha must be finite for `{raw_key}`")

        mod_path, out_slice, b_ready, target_egrid = _resolve_target_entry(raw_key, b, inner_dim)
        mod = _get_lora_module(transformer, mod_path)
        if mod is None:
            raise KeyError(f"LoRA target `{raw_key}` not found in the transformer")

        prev_slices = seen_targets.setdefault(mod_path, set())
        if out_slice in prev_slices or (out_slice is None and prev_slices) or (None in prev_slices):
            raise ValueError(f"Duplicate or overlapping LoRA target `{raw_key}` in `{label}`")
        prev_slices.add(out_slice)

        exp_out, exp_in = mod.logical_shape
        if out_slice is None:
            if (int(b_ready.shape[0]), int(a.shape[1])) != (exp_out, exp_in):
                raise ValueError(
                    f"LoRA `{label}` shape mismatch for `{raw_key}`: "
                    f"got ({b_ready.shape[0]}, {a.shape[1]}), expected ({exp_out}, {exp_in})"
                )
        else:
            start, end = out_slice
            if end > exp_out or (int(b_ready.shape[0]), int(a.shape[1])) != (end - start, exp_in):
                raise ValueError(
                    f"LoRA `{label}` slice shape mismatch for `{raw_key}`: "
                    f"got ({b_ready.shape[0]}, {a.shape[1]}), expected ({end - start}, {exp_in})"
                )

        if eff_scale != 0.0:
            needs_egrid = needs_egrid or target_egrid
        planned.append((mod, a, b_ready, eff_scale, out_slice))

    return planned, needs_egrid


def prepare_nvfp4_specs(specs: list[dict[str, Any]], transformer: Any) -> list[dict[str, Any]]:
    """Validate a custom LoRA stack against `H3NVFP4Transformer` logical shapes without mutating it."""
    if len(specs) > MAX_CUSTOM_ADAPTERS:
        raise ValueError(f"Provide at most {MAX_CUSTOM_ADAPTERS} custom LoRAs")
    for idx, spec in enumerate(specs):
        _compile_spec_plan(spec, transformer, spec.get("label", f"custom:{idx}"))
    return specs


def clear_all_loras(transformer: Any) -> None:
    """Clear all activation-space LoRA branches and optional AdaLN grid on `transformer`."""
    for mod in transformer.modules():
        if isinstance(mod, (H3Linear, H3AdaLN)):
            mod.clear_loras()
    if hasattr(transformer, "set_silu_t_emb_grid"):
        transformer.set_silu_t_emb_grid(None)


def _read_safetensors_cpu(path: str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    return tensors, metadata


def _load_larry_nvfp4(repo: str, filename: str, strength: float, display_name: str) -> dict[str, Any]:
    path = resolve_nvfp4_file(repo, filename)
    tensors, metadata = _read_safetensors_cpu(path)
    decoded = decode_nvfp4_lora(tensors, metadata, {})
    return {
        **decoded,
        "label": f"{repo}/{filename}",
        "display_name": display_name,
        "steps": 6,
        "scale": float(strength),
    }


def _load_lightx_nvfp4(repo: str, filename: str, default_alpha: float) -> dict[str, Any]:
    path = resolve_nvfp4_file(repo, filename)
    tensors, metadata = _read_safetensors_cpu(path)
    decoded = decode_nvfp4_lora(tensors, metadata, {}, default_alpha=default_alpha)
    steps = 8 if "8step" in filename.lower() else 4
    return {
        **decoded,
        "label": f"{repo}/{filename}",
        "display_name": f"LightX ({steps}-step)",
        "steps": steps,
        "scale": 1.0,
    }


def _load_dmad_nvfp4(repo: str, filename: str, revision: str, strength: float) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    if not math.isfinite(strength):
        raise ValueError("DMAD strength must be finite")
    path = filename if os.path.isfile(filename) else hf_hub_download(repo, filename, revision=revision)
    tensors, metadata = _read_safetensors_cpu(path)
    decoded = decode_nvfp4_lora(tensors, metadata, {})
    has_per_tensor_alpha = any(k.endswith((".alpha", ".lora_alpha")) for k in tensors)
    ranks = {a.shape[0] for _, a, _ in decoded["entries"]}
    if not has_per_tensor_alpha:
        if len(ranks) != 1:
            raise ValueError(f"DMAD requires one LoRA rank, found {sorted(ranks)}")
        rank = next(iter(ranks))
        try:
            declared_rank = float(metadata.get("lora_rank", rank))
            alpha = float(metadata.get("lora_alpha", rank))
        except (TypeError, ValueError) as exc:
            raise ValueError("DMAD rank and alpha metadata must be finite numbers") from exc
        if declared_rank != rank:
            raise ValueError(f"DMAD metadata rank {declared_rank} does not match its tensor rank {rank}")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("DMAD alpha must be positive and finite")
    steps = 8 if "8step" in filename.lower() else 4
    variant = "Paper EMA" if "lora_critic" in filename else "Full Critic" if "full_critic" in filename else "Custom"
    return {
        **decoded,
        "label": f"{repo}/{filename}",
        "display_name": f"DMAD {variant} ({steps}-step)",
        "steps": steps,
        "sampler": "dmad",
        "scale": float(strength),
    }


class H3LoRAManager:
    """Manages activation-space Turbo and stacked custom LoRA branches across multi-GPU NVFP4 models."""

    def activate(
        self,
        transformer: Any,
        turbo_spec: dict[str, Any] | None = None,
        custom_specs: list[dict[str, Any]] | None = None,
        egrid_path: str | None = None,
    ) -> dict[str, Any]:
        """Validate, download/verify AdaLN grid if needed, and attach branches atomically on target GPUs."""
        from safetensors import safe_open

        custom_list = list(custom_specs or ())
        if len(custom_list) > MAX_CUSTOM_ADAPTERS:
            raise ValueError(f"Provide at most {MAX_CUSTOM_ADAPTERS} custom LoRAs")

        specs: list[tuple[str, dict[str, Any]]] = []
        if turbo_spec is not None:
            specs.append((turbo_spec.get("label", "turbo"), turbo_spec))
        for idx, spec in enumerate(custom_list):
            specs.append((spec.get("label", f"custom:{idx}"), spec))

        compiled: list[list[tuple[H3Linear | H3AdaLN, torch.Tensor, torch.Tensor, float, tuple[int, int] | None]]] = []
        needs_egrid = False
        for label, spec in specs:
            plan, spec_needs_egrid = _compile_spec_plan(spec, transformer, label)
            compiled.append(plan)
            needs_egrid = needs_egrid or spec_needs_egrid

        grid_tensor: torch.Tensor | None = None
        if needs_egrid:
            resolved_grid = egrid_path or os.environ.get("H3_SILU_TEMB_GRID") or download_egrid()
            with safe_open(resolved_grid, framework="pt", device="cpu") as handle:
                grid_tensor = handle.get_tensor("silu_t_emb_grid")
            expected_dim = int(transformer.config.time_embed_dim)
            if grid_tensor.ndim != 2 or grid_tensor.shape[1] != expected_dim:
                raise ValueError(
                    f"Invalid silu_t_emb_grid shape {tuple(grid_tensor.shape)}; expected (*, {expected_dim})"
                )

        clear_all_loras(transformer)
        if hasattr(transformer, "set_silu_t_emb_grid"):
            transformer.set_silu_t_emb_grid(grid_tensor)

        branch_count = 0
        for plan in compiled:
            memo_a: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}
            for mod, a, b_ready, eff_scale, out_slice in plan:
                if eff_scale == 0.0:
                    continue
                if isinstance(mod, H3AdaLN):
                    dev = mod.linear.target_device
                    target_dtype = torch.float32
                else:
                    dev = mod.target_device
                    target_dtype = torch.float32 if getattr(mod, "upcast_fp32", False) else transformer.compute_dtype

                a_key = (id(a), a.data_ptr(), str(dev), target_dtype)
                a_dev = memo_a.get(a_key)
                if a_dev is None:
                    a_dev = a.detach().to(device=dev, dtype=target_dtype)
                    memo_a[a_key] = a_dev
                b_dev = b_ready.detach().to(device=dev, dtype=target_dtype)

                if isinstance(mod, H3AdaLN):
                    mod.add_lora_branch(a_dev, b_dev, eff_scale)
                else:
                    mod.add_lora_branch(a_dev, b_dev, eff_scale, out_slice=out_slice)
                branch_count += 1

        if hasattr(transformer, "clear_cache"):
            transformer.clear_cache()

        return {"branches": branch_count, "needs_egrid": needs_egrid}

    def clear(self, transformer: Any) -> None:
        """Remove all attached LoRA branches and clear AdaLN grid."""
        clear_all_loras(transformer)
        if hasattr(transformer, "clear_cache"):
            transformer.clear_cache()


_DEFAULT_MANAGER = H3LoRAManager()
_TURBO_SPEC_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_TURBO_SPEC_CACHE_LOCK = threading.RLock()


def _h3_lora_settings() -> dict[str, Any]:
    import h3_lora

    return {
        "larry_repo": h3_lora.LARRY_REPO,
        "larry_file": h3_lora.LARRY_FILE,
        "larry_v4_file": h3_lora.LARRY_V4_FILE,
        "larry_strength": h3_lora.LARRY_STRENGTH,
        "larry_v4_strength": h3_lora.LARRY_V4_STRENGTH,
        "lightx_repo": h3_lora.LIGHTX_REPO,
        "lightx_file": h3_lora.LIGHTX_FILE,
        "lightx_alpha": h3_lora.LIGHTX_ALPHA,
        "dmad_repo": h3_lora.DMAD_REPO,
        "dmad_file": h3_lora.DMAD_FILE,
        "dmad_revision": h3_lora.DMAD_REVISION,
        "dmad_strength": h3_lora.DMAD_STRENGTH,
        "default_lora": h3_lora.DEFAULT_LORA,
    }


def configured_loras() -> dict[str, dict[str, Any]]:
    """Return enabled Turbo LoRA metadata without reading checkpoint weights."""
    cfg = _h3_lora_settings()
    configured: dict[str, dict[str, Any]] = {}
    if cfg["larry_file"].lower() not in ("", "off", "none"):
        configured["larry"] = {
            "display_name": "Larry v1 (ckpt850 EMA)",
            "label": f"{cfg['larry_repo']}/{cfg['larry_file']}",
            "steps": 6,
        }
    if cfg["larry_v4_file"].lower() not in ("", "off", "none"):
        configured["larry_v4"] = {
            "display_name": "Larry v4 (step600 EMA)",
            "label": f"{cfg['larry_repo']}/{cfg['larry_v4_file']}",
            "steps": 6,
        }
    if os.environ.get("H3_LIGHTX", "on").lower() not in ("", "off", "none") and cfg["lightx_file"].lower() not in (
        "", "off", "none"
    ):
        steps = 8 if "8step" in cfg["lightx_file"].lower() else 4
        configured["lightx"] = {
            "display_name": f"LightX ({steps}-step)",
            "label": f"{cfg['lightx_repo']}/{cfg['lightx_file']}",
            "steps": steps,
        }
    if cfg["dmad_file"].lower() not in ("", "off", "none"):
        steps = 8 if "8step" in cfg["dmad_file"].lower() else 4
        variant = (
            "Paper EMA"
            if "lora_critic" in cfg["dmad_file"]
            else "Full Critic"
            if "full_critic" in cfg["dmad_file"]
            else "Custom"
        )
        configured["dmad"] = {
            "display_name": f"DMAD {variant} ({steps}-step)",
            "label": f"{cfg['dmad_repo']}/{cfg['dmad_file']}",
            "steps": steps,
            "sampler": "dmad",
        }
    return configured


def _allow_spec_cache() -> bool:
    return host_ram_gib() >= 44.0 and env_flag("H3_CACHE_LORA_SPECS", default=True)


def _turbo_cache_key(name: str, cfg: dict[str, Any]) -> tuple[Any, ...]:
    if name == "larry":
        return ("larry", cfg["larry_repo"], cfg["larry_file"], cfg["larry_strength"])
    if name == "larry_v4":
        return ("larry_v4", cfg["larry_repo"], cfg["larry_v4_file"], cfg["larry_v4_strength"])
    if name == "lightx":
        return ("lightx", cfg["lightx_repo"], cfg["lightx_file"], cfg["lightx_alpha"])
    if name == "dmad":
        return ("dmad", cfg["dmad_repo"], cfg["dmad_file"], cfg["dmad_revision"], cfg["dmad_strength"])
    return (name,)


def _load_single_turbo(name: str, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    resolved_cfg = _h3_lora_settings() if cfg is None else cfg
    cache_ok = _allow_spec_cache()
    key = _turbo_cache_key(name, resolved_cfg)
    with _TURBO_SPEC_CACHE_LOCK:
        if not cache_ok:
            _TURBO_SPEC_CACHE.clear()
        elif key in _TURBO_SPEC_CACHE:
            return _TURBO_SPEC_CACHE[key]

    if name == "larry":
        spec = _load_larry_nvfp4(
            resolved_cfg["larry_repo"],
            resolved_cfg["larry_file"],
            resolved_cfg["larry_strength"],
            "Larry v1 (ckpt850 EMA)",
        )
    elif name == "larry_v4":
        spec = _load_larry_nvfp4(
            resolved_cfg["larry_repo"],
            resolved_cfg["larry_v4_file"],
            resolved_cfg["larry_v4_strength"],
            "Larry v4 (step600 EMA)",
        )
    elif name == "lightx":
        spec = _load_lightx_nvfp4(resolved_cfg["lightx_repo"], resolved_cfg["lightx_file"], resolved_cfg["lightx_alpha"])
    elif name == "dmad":
        spec = _load_dmad_nvfp4(
            resolved_cfg["dmad_repo"],
            resolved_cfg["dmad_file"],
            resolved_cfg["dmad_revision"],
            resolved_cfg["dmad_strength"],
        )
    else:
        raise ValueError(f"Unknown Turbo LoRA `{name}`")

    if cache_ok:
        with _TURBO_SPEC_CACHE_LOCK:
            _TURBO_SPEC_CACHE[key] = spec
    return spec


def apply_lora(
    transformer: Any,
    *,
    manager: H3LoRAManager | None = None,
    requested_lora: str | None = None,
    lazy: bool | None = None,
) -> str | None:
    """Load enabled Turbo LoRAs for `H3NVFP4Transformer` and attach the startup/requested selection."""
    if getattr(transformer, "_lora_state", None) is not None:
        state = transformer._lora_state
        if not state["valid"] or state["status"] is None:
            raise RuntimeError("LoRA initialization or switching did not complete; reload the model before initialization")
        if requested_lora is not None and requested_lora != "off" and requested_lora not in state["sets"]:
            if requested_lora in state.get("configured", {}):
                spec = _load_single_turbo(requested_lora)
                _compile_spec_plan(spec, transformer, requested_lora)
                state["sets"][requested_lora] = spec
        return state["status"]

    cfg = _h3_lora_settings()
    configured = configured_loras()
    default_name = cfg["default_lora"]
    use_lazy = (requested_lora is not None) or env_flag("H3_LAZY_LORA", default=False) if lazy is None else bool(lazy)

    if requested_lora is not None and requested_lora != "off" and requested_lora not in configured:
        raise ValueError(f"LoRA `{requested_lora}` is not loaded")

    sets: dict[str, dict[str, Any]] = {}
    if use_lazy:
        target = (
            requested_lora
            if requested_lora is not None
            else (default_name if default_name in configured or default_name == "off" else next(iter(configured), "off"))
        )
        if target != "off":
            sets[target] = _load_single_turbo(target, cfg)
        active = target
    else:
        for name in configured:
            sets[name] = _load_single_turbo(name, cfg)
        active = (
            requested_lora
            if requested_lora is not None
            else (default_name if default_name in sets or default_name == "off" else next(iter(sets), "off"))
        )

    for label, spec in sets.items():
        _compile_spec_plan(spec, transformer, label)

    state = {
        "active": "off",
        "sets": sets,
        "configured": configured,
        "custom": [],
        "valid": active == "off",
        "status": None,
        "base_bytes": 0,
        "merge_seconds": 0.0,
    }
    transformer._lora_state = state

    started = time.perf_counter()
    set_active(transformer, active, manager=manager)
    if active != "off":
        state["merge_seconds"] = time.perf_counter() - started

    if not configured:
        state["status"] = "No Turbo LoRA loaded"
        return None

    mode_desc = "activation-space, lazy" if use_lazy else "activation-space"
    described = ", ".join(
        f"`{name}` ({sets[name]['label']}, {len(sets[name]['entries'])} branches)"
        if name in sets
        else f"`{name}` ({meta['label']}, lazy)"
        for name, meta in configured.items()
    )
    state["status"] = f"LoRAs loaded ({mode_desc}): {described} · startup `{active}`"
    return state["status"]


def set_active(
    transformer: Any,
    name: str,
    custom_adapters: list[dict[str, Any]] | None = None,
    *,
    egrid_path: str | None = None,
    manager: H3LoRAManager | None = None,
) -> str:
    """Attach active Turbo + custom LoRA stack onto `H3NVFP4Transformer` in activation space."""
    mgr = _DEFAULT_MANAGER if manager is None else manager
    state = getattr(transformer, "_lora_state", None)
    if state is None:
        if name != "off":
            raise ValueError(f"LoRA `{name}` is not loaded")
        if not custom_adapters:
            mgr.clear(transformer)
            return "off"
        state = {
            "active": "off",
            "sets": {},
            "configured": {},
            "custom": [],
            "valid": True,
            "status": "No Turbo LoRA loaded",
            "base_bytes": 0,
            "merge_seconds": 0.0,
        }
        transformer._lora_state = state

    if name != "off" and name not in state["sets"]:
        if name in state.get("configured", {}):
            spec = _load_single_turbo(name)
            _compile_spec_plan(spec, transformer, name)
            state["sets"][name] = spec
        else:
            raise ValueError(f"LoRA `{name}` is not loaded")

    custom = state.get("custom", []) if custom_adapters is None else list(custom_adapters)
    signature = lambda specs: tuple((spec.get("id", id(spec)), spec.get("scale", 1.0)) for spec in specs)
    if state["active"] == name and state["valid"] and signature(custom) == signature(state.get("custom", [])):
        return name

    turbo_spec = state["sets"][name] if name != "off" else None
    mgr.activate(transformer, turbo_spec=turbo_spec, custom_specs=custom, egrid_path=egrid_path)
    state["custom"] = custom
    state["active"] = name
    state["valid"] = True
    return name


def available(transformer: Any) -> list[str]:
    """Return configured/loaded NVFP4 Turbo LoRA names plus `off`."""
    state = getattr(transformer, "_lora_state", None) if transformer is not None else None
    if not state:
        return ["off"]
    names = set(state.get("sets", {})) | set(state.get("configured", {}))
    return sorted(names) + ["off"]
