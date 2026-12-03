"""Turbo LoRAs merged from immutable original weights, without cumulative rounding drift.

Original CPU tensors are retained before the first merge. CPU live parameters get separate storage once, at
startup, before AoTI is installed. Keeping the originals preserves safetensors mappings when the loader uses
them; otherwise their storage consumes ordinary host RAM. Subsequent switches always compute base + delta and
copy into the live parameters. No rounded update is subtracted, and switching off restores the original bits.

The adapters use reference or native diffusers weight layouts:

* `larry` (`larryvrh/MiniMax-H3-Turbo-Lora`) targets the *reference* (ComfyUI) module tree — `blocks.N.attn.qkv_proj`,
  `blocks.N.mlp.fc1`, `token_refiner.blocks.N`, `final_layer.adaln_proj.linear` — with `alpha == rank` (scale 1).
  Each delta gets the same transform the base weights got in the diffusers conversion
  (`scripts/convert_minimax_h3_to_diffusers.py`, huggingface/diffusers#14371): fused-QKV row thirds onto
  `attn.to_q/k/v`, the `SwiGLU` gate/value swap onto `ff.net.0.proj`, `fc2` -> `ff.net.2`,
  `blocks.` -> `transformer_blocks.`, `token_refiner.blocks.` -> `token_refiner.refiner_blocks.`,
  `final_layer.adaln_proj.linear` -> `norm_out.linear`. The row transforms are applied to `lora_B` directly
  (rows of `B @ A` are rows of `B`), so no full delta is ever materialized at load.

* `lightx` (`lightx2v/Minimax-h3-Turbo`) is a PEFT checkpoint against the diffusers tree itself —
  `transformer_blocks.N.attn.to_q.lora_A.default.weight` and friends — rank 128, `alpha == 8`, so the fold scale is
  `8 / 128 = 0.0625` (matching `set_adapters(weights=1.0)` in their inference script). Keys map name-for-name.

* `dmad` (`ZhengmingYu/DMAD`) uses native diffusers names with `.lora.down/up.weight` attention pairs and
  `.lora_A/B.weight` feed-forward pairs, rank 128 and alpha 128. It uses the DMAD re-noise sampler with four model
  evaluations by default and separate video/audio shifts of 12/2; its factors need no reference-layout conversion.

`larry_v4` uses the same reference layout as `larry`. `H3_LORA` and `H3_LORA_V4` select their files (`off` skips
loading either one), `H3_LIGHTX=off` skips lightx, `H3_DMAD_FILE=off` skips DMAD, and `H3_LORA_DEFAULT` selects
the initial set or `off`. DMAD defaults to Full Critic; selecting the Paper EMA file replaces it in the same slot.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import os
import time

import torch

LARRY_REPO = os.environ.get("H3_LORA_REPO", "larryvrh/MiniMax-H3-Turbo-Lora")
# The recommended default per the model card: ckpt850 EMA (final checkpoint of the round, sharp at 4 steps).
LARRY_FILE = os.environ.get("H3_LORA", "minimax_h3_turbo_4step_ema_ckpt850.safetensors")
LARRY_V4_FILE = os.environ.get("H3_LORA_V4", "minimax_h3_turbo_v4_step600_ema.safetensors")
LIGHTX_REPO = os.environ.get("H3_LIGHTX_REPO", "lightx2v/Minimax-h3-Turbo")
LIGHTX_FILE = os.environ.get("H3_LIGHTX_FILE", "minimax_h3_fl2v_turbo_4step_v0.1.safetensors")
LIGHTX_ALPHA = 8
DMAD_REPO = os.environ.get("H3_DMAD_REPO", "ZhengmingYu/DMAD")
DMAD_FILE = os.environ.get("H3_DMAD_FILE", "minimax_h3/dmad_minimax_h3_4step_full_critic.safetensors")
DMAD_REVISION = os.environ.get("H3_DMAD_REVISION", "bcfb2f971bc2c999418c678707e70505a9ec88da")
DMAD_STRENGTH = float(os.environ.get("H3_DMAD_STRENGTH", "1.0"))
# The card's sharpness/artifact dial for the larry LoRA: >1 against blurry ghosting/smear, <1 against grain.
LARRY_STRENGTH = float(os.environ.get("H3_LORA_STRENGTH", "1.0"))
LARRY_V4_STRENGTH = float(os.environ.get("H3_LORA_V4_STRENGTH", "1.0"))
DEFAULT_LORA = os.environ.get("H3_LORA_DEFAULT", "larry_v4")
_ROWS_PER_CHUNK = 512
_CUDA_BASE_STAGE_BYTES = 256 * 1024**2

# Direct 2-D projections in the reference H3 tree. These are pure renames in the pinned diffusers converter;
# unlike fused QKV and SwiGLU below, their LoRA factors need no row permutation.
REFERENCE_MODULES = {
    "video_patch_proj": "proj_in",
    "audio_patch_proj": "audio_proj_in",
    "condition_proj": "context_embedder",
    "time_embedder.proj_in": "time_embedder.linear_1",
    "time_embedder.proj_out": "time_embedder.linear_2",
    "final_layer.adaln_proj.linear": "norm_out.linear",
    "final_layer.video_out": "proj_out",
    "final_layer.audio_out": "audio_proj_out",
}


def _larry_targets(name: str, b: torch.Tensor, inner_dim: int) -> list[tuple[str, torch.Tensor]]:
    """Map one reference-tree base name and its `lora_B` onto diffusers parameter key + row-transformed B."""
    if name in REFERENCE_MODULES:
        return [(REFERENCE_MODULES[name] + ".weight", b)]
    if name.startswith("token_refiner.blocks."):
        target = name.replace("token_refiner.blocks.", "token_refiner.refiner_blocks.", 1)
    elif name.startswith("blocks."):
        target = name.replace("blocks.", "transformer_blocks.", 1)
    else:
        target = name

    if target.endswith(".attn.qkv_proj"):
        prefix = target.removesuffix("qkv_proj")
        return [
            (f"{prefix}to_{kind}.weight", part.contiguous())
            for kind, part in zip(("q", "k", "v"), b.split(inner_dim, dim=0))
        ]
    if target.endswith(".mlp.fc1"):
        gate, value = b.chunk(2, dim=0)
        return [(target.replace(".mlp.fc1", ".ff.net.0.proj") + ".weight", torch.cat([value, gate]).contiguous())]
    if target.endswith(".mlp.fc2"):
        return [(target.replace(".mlp.fc2", ".ff.net.2") + ".weight", b)]
    if target.endswith(".attn.out_proj"):
        return [(target.replace(".attn.out_proj", ".attn.to_out.0") + ".weight", b)]
    # `adaln_proj.linear` (block-level and the final `norm_out.linear`): identical row layout on both sides.
    return [(target + ".weight", b)]


def _load_larry(inner_dim: int, filename=LARRY_FILE, strength=LARRY_STRENGTH, display_name="Larry v1 (ckpt850 EMA)") -> dict:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    lora = load_file(hf_hub_download(LARRY_REPO, filename))
    bases = sorted({key.rsplit(".lora_", 1)[0] for key in lora})
    entries = []
    for name in bases:
        a = lora[f"{name}.lora_A.weight"]
        b = lora[f"{name}.lora_B.weight"]
        entries.extend((key, a, b_part) for key, b_part in _larry_targets(name, b, inner_dim))
    return {
        "label": f"{LARRY_REPO}/{filename}",
        "display_name": display_name,
        "steps": 6,
        "scale": strength,  # alpha == rank in both Larry files
        "entries": entries,
    }


def _load_lightx() -> dict:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    lora = load_file(hf_hub_download(LIGHTX_REPO, LIGHTX_FILE))
    suffix_a, suffix_b = ".lora_A.default.weight", ".lora_B.default.weight"
    bases = sorted({key[: -len(suffix_a)] for key in lora if key.endswith(suffix_a)})
    ranks = {lora[f"{name}{suffix_a}"].shape[0] for name in bases}
    if len(ranks) != 1:
        raise ValueError(f"Mixed LoRA ranks in {LIGHTX_FILE}: {sorted(ranks)}")
    entries = [(f"{name}.weight", lora[f"{name}{suffix_a}"], lora[f"{name}{suffix_b}"]) for name in bases]
    return {
        "label": f"{LIGHTX_REPO}/{LIGHTX_FILE}",
        "display_name": "LightX (4-step)",
        "steps": 4,
        "scale": LIGHTX_ALPHA / ranks.pop(),
        "entries": entries,
    }


def _load_dmad(inner_dim: int) -> dict:
    """Read one pinned native DMAD adapter on CPU, sharing the strict ordinary-adapter parser."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from h3_custom_lora import decode_adapter

    if not math.isfinite(DMAD_STRENGTH):
        raise ValueError("DMAD strength must be finite")
    path = hf_hub_download(DMAD_REPO, DMAD_FILE, revision=DMAD_REVISION)
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        tensors = {key: file.get_tensor(key) for key in file.keys()}
    decoded = decode_adapter(tensors, metadata, {}, inner_dim)
    ranks = {a.shape[0] for _, a, _ in decoded["entries"]}
    if len(ranks) != 1:
        raise ValueError(f"DMAD requires one LoRA rank, found {sorted(ranks)}")
    rank = ranks.pop()
    try:
        declared_rank = float(metadata.get("lora_rank", rank))
        alpha = float(metadata.get("lora_alpha", rank))
    except (TypeError, ValueError) as error:
        raise ValueError("DMAD rank and alpha metadata must be finite numbers") from error
    if declared_rank != rank:
        raise ValueError(f"DMAD metadata rank {declared_rank} does not match its tensor rank {rank}")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("DMAD alpha must be positive and finite")
    # Match the official loader: alpha/rank controls each delta, while the file's descriptive lora_scale
    # metadata is not an additional multiplier or an equality constraint on alpha/rank.
    variant = "Paper EMA" if "lora_critic" in DMAD_FILE else "Full Critic" if "full_critic" in DMAD_FILE else "Custom"
    return {
        **decoded,
        "label": f"{DMAD_REPO}/{DMAD_FILE}",
        "display_name": f"DMAD {variant} (4-step)",
        "steps": 4,
        "sampler": "dmad",
        "scale": DMAD_STRENGTH,
    }


def _prepare_sets(sets, params) -> set[str]:
    """Validate every adapter before changing any model parameter."""
    targets = set()
    for name, spec in sets.items():
        if not math.isfinite(spec["scale"]):
            raise ValueError(f"LoRA `{name}` strength must be finite")
        updates = {}
        for key, a, b in spec["entries"]:
            param = params.get(key)
            if param is None:
                raise KeyError(f"LoRA target `{key}` not found in the transformer")
            if key in updates:
                raise ValueError(f"Duplicate LoRA target `{key}` in `{name}`")
            if (param.ndim != 2 or a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]
                    or tuple(param.shape) != (b.shape[0], a.shape[1])):
                raise ValueError(f"LoRA `{name}` shape mismatch for `{key}`")
            if not param.is_floating_point() or param.device.type == "meta":
                raise ValueError(f"LoRA target `{key}` must be a materialized floating-point parameter")
            if not math.isfinite(spec.get("target_scales", {}).get(key, 1.0) * spec["scale"]):
                raise ValueError(f"LoRA `{name}` alpha must be finite")
            updates[key] = (a, b)
        if not updates:
            raise ValueError(f"LoRA `{name}` contains no updates")
        spec["updates"] = updates
        targets.update(updates)
    return targets


@torch.no_grad()
def _capture_originals(params, targets):
    """Separate originals from live storage once, before any merge or AoTI binding."""
    originals = {}
    for key in sorted(targets):
        param = params[key]
        if param.device.type == "cpu":
            original = param.detach()
            # Keep the loader's original storage (often a clean file mapping). Only live weights are copied.
            param.data = param.detach().clone()
        else:
            original = param.detach().to(device="cpu", copy=True)
        originals[key] = original
    return originals


@torch.no_grad()
def _merge_weight_cuda(param, base, updates, key):
    """Upload each factor once and a bounded native-dtype base stage; keep FP32 computation row-chunked."""
    device = param.device
    row_bytes = base.shape[1] * base.element_size()
    if row_bytes > _CUDA_BASE_STAGE_BYTES:
        raise ValueError(f"LoRA target `{key}` has a row larger than the CUDA staging budget")
    rows_per_stage = max(1, _CUDA_BASE_STAGE_BYTES // max(1, row_bytes))
    prepared = [(a.to(device=device, dtype=torch.float32, non_blocking=True),
                 b.to(device=device, dtype=torch.float32, non_blocking=True), scale)
                for (a, b), scale in updates]
    finite = torch.ones((), device=device, dtype=torch.bool)
    for stage_start in range(0, base.shape[0], rows_per_stage):
        stage_stop = min(stage_start + rows_per_stage, base.shape[0])
        # Transfer the source dtype unchanged, amortizing pageable-memory staging and driver overhead over
        # a larger contiguous copy. Cold mmap reads are still required and may dominate the first switch.
        base_stage = base[stage_start:stage_stop].to(device=device, non_blocking=True)
        for start in range(stage_start, stage_stop, _ROWS_PER_CHUNK):
            stop = min(start + _ROWS_PER_CHUNK, stage_stop)
            merged = base_stage[start - stage_start:stop - stage_start].float()
            for a32, b32, scale in prepared:
                delta = b32[start:stop] @ a32
                merged = merged + delta * scale
            rounded = merged.to(dtype=param.dtype)
            minimum, maximum = torch.aminmax(rounded)
            finite.logical_and_(torch.isfinite(minimum) & torch.isfinite(maximum))
            param[start:stop].copy_(rounded, non_blocking=True)
        # Release before allocating the next stage so two complete staging buffers are never live together.
        del base_stage
    # One host synchronization per target. The caller marks the state invalid before any writes, so an
    # overflow here cannot lead to inference and the complete affected state is restored on retry.
    if not finite:
        raise ValueError(f"LoRA merge overflow for `{key}`; check the adapter weights, alpha and strength")


@torch.no_grad()
def _merge_weight(param, base, updates, key):
    """Merge on the live device without caching a second complete copy of the model."""
    if not updates:
        param.copy_(base, non_blocking=param.device.type == "cuda")
        return
    if param.device.type == "cuda":
        return _merge_weight_cuda(param, base, updates, key)
    prepared = [(a.to(device=param.device, dtype=torch.float32), b, scale) for (a, b), scale in updates]
    for start in range(0, base.shape[0], _ROWS_PER_CHUNK):
        stop = start + _ROWS_PER_CHUNK
        # Every addition is out-of-place, so an FP32 CPU base is never mutated through its alias.
        merged = base[start:stop].to(device=param.device, dtype=torch.float32)
        for a32, b, scale in prepared:
            b32 = b[start:stop].to(device=param.device, dtype=torch.float32)
            delta = b32 @ a32
            merged = merged + delta * scale
        rounded = merged.to(dtype=param.dtype)
        minimum, maximum = torch.aminmax(rounded)
        if not (torch.isfinite(minimum) & torch.isfinite(maximum)):
            raise ValueError(f"LoRA merge overflow for `{key}`; check the adapter weights, alpha and strength")
        param[start:stop].copy_(rounded)


@contextmanager
def _strict_cuda_matmul(enabled):
    """Do actual FP32 CUDA merges even inside inference autocast; restore the caller's precision setting."""
    if not enabled:
        yield
        return
    backend = torch.backends.cuda.matmul
    previous = backend.fp32_precision
    try:
        backend.fp32_precision = "ieee"
        with torch.autocast(device_type="cuda", enabled=False):
            yield
    finally:
        backend.fp32_precision = previous


@torch.no_grad()
def _write_from_originals(state, params, name, targets):
    specs = ([state["sets"][name]] if name != "off" else []) + state.get("pending_custom", state.get("custom", []))
    ordered = sorted(targets)
    cuda_devices = {params[key].device for key in ordered if params[key].device.type == "cuda"}
    started = last_report = time.perf_counter()
    completed = 0
    succeeded = False
    print(f"[lora] merge started: Turbo `{name}`, {len(specs) - int(name != 'off')} ordinary adapters, "
          f"{len(ordered)} target weights · {'CUDA' if cuda_devices else 'CPU'} FP32", flush=True)
    try:
        with _strict_cuda_matmul(bool(cuda_devices)):
            for key in ordered:
                param, base = params[key], state["base_weights"][key]
                if tuple(param.shape) != tuple(base.shape) or param.dtype != base.dtype:
                    raise ValueError(f"LoRA target `{key}` changed shape or dtype after initialization")
                updates = [(spec["updates"][key], spec["scale"] * spec.get("target_scales", {}).get(key, 1.0))
                           for spec in specs if key in spec["updates"] and spec["scale"] != 0]
                _merge_weight(param, base, updates, key)
                completed += 1
                now = time.perf_counter()
                if now - last_report >= 60 and completed < len(ordered):
                    print(f"[lora] merge progress: {completed}/{len(ordered)} target weights in {now - started:.0f}s", flush=True)
                    last_report = now
            # Plain base restoration also uses asynchronous copies. Complete those before reporting success,
            # restoring global precision, or allowing a subsequent inference transaction.
            for device in cuda_devices:
                torch.cuda.synchronize(device)
            succeeded = True
    finally:
        outcome = "completed" if succeeded else "interrupted"
        print(f"[lora] merge {outcome}: {completed}/{len(ordered)} target weights "
              f"in {time.perf_counter() - started:.1f}s", flush=True)


def available() -> list[str]:
    """The LoRA sets that were loaded or configured at startup, plus `off`."""
    state = getattr(_PIPE_TRANSFORMER, "_lora_state", None) if _PIPE_TRANSFORMER is not None else None
    if not state:
        return ["off"]
    names = set(state.get("sets", {})) | set(state.get("configured", {}))
    return sorted(names) + ["off"]


_PIPE_TRANSFORMER = None


from h3_runtime import is_nvfp4_transformer as _is_nvfp4_transformer


def apply_lora(transformer, *, requested_lora: str | None = None, lazy: bool | None = None) -> str | None:
    """Load enabled adapters and retain the original weights once. Called before installing AoTI."""
    global _PIPE_TRANSFORMER
    _PIPE_TRANSFORMER = transformer
    if _is_nvfp4_transformer(transformer):
        import h3_lora_nvfp4

        return h3_lora_nvfp4.apply_lora(transformer, requested_lora=requested_lora, lazy=lazy)
    if getattr(transformer, "_lora_state", None) is not None:
        state = transformer._lora_state
        if not state["valid"] or state["status"] is None:
            raise RuntimeError("LoRA initialization or switching did not complete; reload the model before initialization")
        return state["status"]

    inner_dim = transformer.config.num_attention_heads * transformer.config.attention_head_dim
    sets = {}
    if LARRY_FILE.lower() not in ("", "off", "none"):
        sets["larry"] = _load_larry(inner_dim, LARRY_FILE, LARRY_STRENGTH)
    if LARRY_V4_FILE.lower() not in ("", "off", "none"):
        sets["larry_v4"] = _load_larry(inner_dim, LARRY_V4_FILE, LARRY_V4_STRENGTH, "Larry v4 (step600 EMA)")
    if os.environ.get("H3_LIGHTX", "on").lower() not in ("", "off", "none"):
        sets["lightx"] = _load_lightx()
    if DMAD_FILE.lower() not in ("", "off", "none"):
        sets["dmad"] = _load_dmad(inner_dim)
    active = DEFAULT_LORA if DEFAULT_LORA in sets or DEFAULT_LORA == "off" else next(iter(sets), "off")
    params = dict(transformer.named_parameters())
    targets = _prepare_sets(sets, params)
    originals = _capture_originals(params, targets)
    state = {"active": "off", "sets": sets, "custom": [], "base_weights": originals, "valid": True, "status": None,
             "base_bytes": sum(value.numel() * value.element_size() for value in originals.values()),
             "merge_seconds": None}
    transformer._lora_state = state
    started = time.perf_counter()
    set_active(transformer, active)
    if active != "off":
        state["merge_seconds"] = time.perf_counter() - started
    state["status"] = (
        f"LoRAs loaded: "
        + ", ".join(f"`{name}` ({spec['label']}, {len(spec['entries'])} weights)" for name, spec in sets.items())
        + f" · startup `{active}`"
    )
    if not sets:
        state["status"] = "No Turbo LoRA loaded"
        return None
    return state["status"]


_CUDA_MERGE_TRANSFER_BYTES_PER_SECOND = 0.5e9
_CUDA_MERGE_FLOPS_PER_SECOND = 0.5e12
_CUDA_MERGE_FIXED_SECONDS = 15
_CUDA_MERGE_SECONDS_PER_TARGET = 0.025


def _adapter_cuda_seconds(spec) -> float:
    """Estimate streamed FP32 factor uploads and low-rank products from shapes, without accessing tensor data."""
    if spec.get("scale", 1.0) == 0:
        return 0.0
    entries = spec.get("entries")
    if entries is None:
        entries = [(key, a, b) for key, (a, b) in spec.get("updates", {}).items()]
    factor_bytes, flops = 0, 0
    for key, a, b in entries:
        if spec.get("target_scales", {}).get(key, 1.0) == 0:
            continue
        # A is transferred once per target and B once across its row chunks. Budget their FP32 sizes even
        # when the source is BF16, so the estimate does not depend on where the driver performs conversion.
        factor_bytes += 4 * (a.numel() + b.numel())
        flops += 2 * b.shape[0] * a.shape[1] * a.shape[0]
    return factor_bytes / _CUDA_MERGE_TRANSFER_BYTES_PER_SECOND + flops / _CUDA_MERGE_FLOPS_PER_SECOND


def _cuda_switch_allowance(state, params, custom_adapters) -> int:
    # A reused worker may hold ordinary adapters whose targets are absent from the parent's base_weights.
    # Budget restoring every eligible 2-D parameter, rather than assuming the parent's active set is a hit.
    base_bytes = max(state.get("base_bytes", 0), sum(param.numel() * param.element_size() for param in params.values()))
    target_count = max(len(params), len(state.get("base_weights", {})))
    turbo = max((_adapter_cuda_seconds(spec) for spec in state.get("sets", {}).values()), default=0.0)
    custom = state.get("custom", []) if custom_adapters is None else custom_adapters
    ordinary = sum(_adapter_cuda_seconds(spec) for spec in custom)
    # These deliberately conservative effective rates cover pageable host transfers, small GEMMs and driver
    # overhead. They describe actual CUDA work, not CPU startup time, and grow with model size and adapter rank.
    seconds = (_CUDA_MERGE_FIXED_SECONDS + base_bytes / _CUDA_MERGE_TRANSFER_BYTES_PER_SECOND
               + turbo + ordinary + target_count * _CUDA_MERGE_SECONDS_PER_TARGET)
    return max(60, math.ceil(seconds))


def switch_time_allowance(transformer, custom_adapters: list[dict] | None = None, merge_device: str | None = None) -> int:
    """Book merge work without treating slow CPU initialization as a CUDA benchmark.

    Pass merge_device="cuda" when placement moves weights to CUDA before switching. When omitted, only an
    entirely CUDA-resident set of eligible parameters selects the CUDA estimate. CPU/offload retains the
    historical startup-based estimate. H3_LORA_SWITCH_SECONDS overrides either nonempty-model path.
    """
    if merge_device not in (None, "cpu", "cuda"):
        raise ValueError("merge_device must be cpu, cuda or None")
    if _is_nvfp4_transformer(transformer):
        override = os.environ.get("H3_LORA_SWITCH_SECONDS")
        if override is not None:
            seconds = float(override)
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError("H3_LORA_SWITCH_SECONDS must be a finite non-negative number")
            return math.ceil(seconds)
        return 0
    state = getattr(transformer, "_lora_state", None)
    named_parameters = getattr(transformer, "named_parameters", None)
    params = {key: param for key, param in named_parameters()
              if param.ndim == 2 and param.is_floating_point()} if named_parameters is not None else {}
    on_cuda = merge_device == "cuda" or (merge_device is None and bool(params)
                                         and all(param.device.type == "cuda" for param in params.values()))
    if not state:
        if not custom_adapters and not (on_cuda and transformer is not None):
            return 0
        state = {"sets": {}, "custom": [], "merge_seconds": None, "base_bytes": 0}
    if not on_cuda and not state["sets"] and not custom_adapters and not state.get("custom"):
        return 0
    override = os.environ.get("H3_LORA_SWITCH_SECONDS")
    if override is not None:
        seconds = float(override)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("H3_LORA_SWITCH_SECONDS must be a finite non-negative number")
        return math.ceil(seconds)
    if on_cuda:
        return _cuda_switch_allowance(state, params, custom_adapters)
    elapsed = state["merge_seconds"]
    ordinary_count = max(len(custom_adapters or []), len(state.get("custom", [])))
    if elapsed is None:
        return 120 * (1 + ordinary_count)  # Startup selected off, so no merge has been measured.
    # Each additional adapter incurs its own low-rank products, while the base copy is shared.
    return max(60, math.ceil(1.5 * elapsed * (1 + ordinary_count) + state["base_bytes"] / 2e9 + 15))


def set_active(transformer, name: str, custom_adapters: list[dict] | None = None) -> str:
    """Compose Turbo and ordinary adapters once from base, under the caller's inference lock.

    Omit custom_adapters to retain the current ordinary stack; [] explicitly removes it.
    prepare_adapters() performs Hub I/O before GPU allocation; this function never downloads.
    """
    global _PIPE_TRANSFORMER
    if _is_nvfp4_transformer(transformer):
        import h3_lora_nvfp4

        _PIPE_TRANSFORMER = transformer
        return h3_lora_nvfp4.set_active(transformer, name, custom_adapters=custom_adapters)
    state = getattr(transformer, "_lora_state", None)
    if state is None:
        if name != "off":
            raise ValueError(f"LoRA `{name}` is not loaded")
        if not custom_adapters:
            return "off"
        # Ordinary adapters also work when the app deliberately skips Turbo initialization entirely.
        state = {"active": "off", "sets": {}, "custom": [], "base_weights": {}, "valid": True,
                 "status": "No Turbo LoRA loaded", "base_bytes": 0, "merge_seconds": None}
        transformer._lora_state = state
        _PIPE_TRANSFORMER = transformer
    if name != "off" and name not in state["sets"]:
        raise ValueError(f"LoRA `{name}` is not loaded")
    params = dict(transformer.named_parameters())
    custom = state.get("custom", []) if custom_adapters is None else list(custom_adapters)
    custom_sets = {f"custom:{i}": spec for i, spec in enumerate(custom)}
    custom_targets = _prepare_sets(custom_sets, params)
    signature = lambda specs: tuple((spec.get("id", id(spec)), spec["scale"]) for spec in specs)
    if state["active"] == name and state["valid"] and signature(custom) == signature(state.get("custom", [])):
        return name
    # Previously untargeted parameters are still pristine. Capture only these, after validating the whole stack.
    new_targets = custom_targets - state["base_weights"].keys()
    previous_targets = set(state["sets"].get(state["active"], {}).get("updates", {}))
    previous_targets.update(key for spec in state.get("custom", []) for key in spec["updates"])
    if new_targets & previous_targets:
        raise RuntimeError("Original weights for an active adapter are missing; reload the model before switching")
    state["base_weights"].update(_capture_originals(params, new_targets))
    state["base_bytes"] = sum(value.numel() * value.element_size() for value in state["base_weights"].values())
    if state["valid"]:
        old = state["sets"].get(state["active"], {})
        new = state["sets"].get(name, {})
        targets = set(old.get("updates", {})) | set(new.get("updates", {})) | custom_targets
        targets.update(key for spec in state.get("custom", []) for key in spec["updates"])
    else:
        # A failed copy can leave only part of the previous switch written. Rebuild every target on retry.
        targets = set(state["base_weights"])
    state["valid"] = False
    state["pending_custom"] = custom
    try:
        _write_from_originals(state, params, name, targets)
    finally:
        import h3_aoti

        h3_aoti.invalidate_weights(transformer)
        state.pop("pending_custom", None)
    state["custom"] = custom
    state["active"], state["valid"] = name, True
    return name


def set_enabled(transformer, enabled: bool) -> bool:
    """Backwards-compatible boolean toggle over the default set."""
    return set_active(transformer, DEFAULT_LORA if enabled else "off") != "off"
