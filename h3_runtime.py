"""Hardware detection, selective Hub snapshots, and stage-lifecycle management."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import inspect
import os
import threading
from typing import Any, Callable

import torch

from h3_compat import env_bool as _env_bool, host_ram_gib

DEFAULT_CONFIG_REPO = "MiniMaxAI/MiniMax-H3"
DEFAULT_NVFP4_REPO = "lilcheaty/MiniMax-H3-NVFP4"
DEFAULT_FP8_REPO = "Comfy-Org/MiniMax-H3"
DEFAULT_FP8_MIN_VRAM_GIB = 70.0
_QUANT_ALIASES = {
    "auto": "auto",
    "nvfp4": "nvfp4",
    "q4": "nvfp4",
    "fp4": "nvfp4",
    "4bit": "nvfp4",
    "fp8": "fp8",
    "q8": "fp8",
    "8bit": "fp8",
}

_CONFIG_CORE_PATTERNS = (
    "model_index.json",
    "modular_model_index.json",
    "scheduler/*.json",
    "audio_scheduler/*.json",
    "vae/config.json",
    "audio_vae/config.json",
    "transformer/config.json",
    "transformer_ref/config.json",
)
_CONFIG_TEXT_PATTERNS = (
    "text_encoder/*.json",
    "text_encoder/*.txt",
    "tokenizer/*.json",
    "tokenizer/*.txt",
    "processor/*.json",
    "processor/*.txt",
)
_CONFIG_IGNORE_PATTERNS = (
    "*.safetensors",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.onnx",
    "*.gguf",
    "*.msgpack",
    "*.mp4",
    "*.png",
    "*.jpg",
)


@dataclass(frozen=True)
class HardwareProfile:
    """Resolved hardware capabilities and residency policy for MiniMax-H3."""

    name: str
    devices: tuple[torch.device, ...]
    compute_dtype: torch.dtype
    attention_backend: str
    use_native_nvfp4: bool
    evict_on_phase_exit: bool
    keep_dit_resident: bool
    keep_conditioner_resident: bool
    allow_dual_dit_resident: bool
    dit_split_block: int | None
    qwen_split_layer: int | None
    mlp_chunk_tokens: int
    vae_tile_size: int
    cache_dit_enabled: bool
    host_ram_gib: float = 0.0
    total_vram_gib: float = 0.0
    sm_capability: tuple[int, int] = (0, 0)
    dit_quant: str = "nvfp4"


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return int(raw.strip())


@contextmanager
def empty_weights_context():
    """Instantiate modules without allocating dense weight memory (prefers `accelerate`)."""
    try:
        from accelerate import init_empty_weights
    except ImportError:
        with torch.device("meta"):
            yield
        return
    try:
        cm = init_empty_weights(include_buffers=False)
    except TypeError:
        cm = init_empty_weights()
    with cm:
        yield


def is_nvfp4_transformer(module: Any) -> bool:
    """Return True iff `module` is an `H3NVFP4Transformer` instance."""
    if module is None:
        return False
    try:
        from h3_nvfp4 import H3NVFP4Transformer

        return isinstance(module, H3NVFP4Transformer)
    except ImportError:
        return False


def _parse_cuda_major(cuda_version: str | None) -> int:
    if not cuda_version:
        return 0
    try:
        return int(str(cuda_version).split(".")[0])
    except ValueError:
        return 0


def _parse_device_props(props: Any) -> tuple[tuple[int, int], float]:
    if isinstance(props, dict):
        major, minor = int(props.get("major", 0)), int(props.get("minor", 0))
        mem = float(props.get("total_memory", 0))
    else:
        major, minor = int(getattr(props, "major", 0)), int(getattr(props, "minor", 0))
        mem = float(getattr(props, "total_memory", 0))
    return (major, minor), mem / (1024.0 ** 3)


def _default_native_nvfp4_probe(sm: tuple[int, int], cuda_major: int) -> bool:
    if sm < (10, 0) or cuda_major < 13:
        return False
    from h3_nvfp4_ops import has_blackwell_w4a4

    return has_blackwell_w4a4()


def select_compute_dtype(target: HardwareProfile | tuple[int, int]) -> torch.dtype:
    """Return `float16` for SM < 8.0, `bfloat16` for SM >= 8.0."""
    if isinstance(target, HardwareProfile):
        return target.compute_dtype
    return torch.float16 if target < (8, 0) else torch.bfloat16


def select_attention_backend(target: HardwareProfile | tuple[int, int] | None) -> str:
    """Return `_native_efficient` for SM < 8.0, `_native_cudnn` for SM >= 8.0, else `native`."""
    if isinstance(target, HardwareProfile):
        return target.attention_backend
    if target is None or target <= (0, 0):
        return "native"
    return "_native_efficient" if target < (8, 0) else "_native_cudnn"


def resolve_dit_quant(vram_gib: float, quant_override: str | None = None) -> str:
    """Choose `fp8` (8-bit, 21 GB) on high-VRAM single GPUs (>= 70 GiB) or `nvfp4` (4-bit, 12.5 GB) otherwise."""
    raw = (quant_override if quant_override is not None else os.environ.get("H3_QUANT", "auto")).strip().lower()
    mode = _QUANT_ALIASES.get(raw)
    if mode is None:
        raise ValueError(f"Unsupported H3_QUANT={raw!r}. Choose one of: auto, nvfp4 (q4), fp8 (q8).")
    if mode != "auto":
        return mode
    threshold_raw = os.environ.get("H3_FP8_MIN_VRAM_GIB", "").strip()
    try:
        threshold = float(threshold_raw) if threshold_raw else DEFAULT_FP8_MIN_VRAM_GIB
    except ValueError:
        threshold = DEFAULT_FP8_MIN_VRAM_GIB
    return "fp8" if float(vram_gib) >= threshold else "nvfp4"


def resolve_dit_source(
    profile: HardwareProfile,
    mode_name: str = "basic",
    *,
    quant_override: str | None = None,
    nvfp4_repo: str | None = None,
    fp8_repo: str | None = None,
) -> tuple[str, str, str]:
    """Return `(repo_id, filename, quant_label)` for the selected DiT precision and workflow mode."""
    quant = (
        resolve_dit_quant(profile.total_vram_gib / max(1, len(profile.devices)), quant_override)
        if quant_override is not None
        else (getattr(profile, "dit_quant", None) or "nvfp4")
    )
    is_ref = mode_name == "reference"
    if quant == "fp8":
        repo = fp8_repo or os.environ.get("H3_FP8_REPO", DEFAULT_FP8_REPO)
        fname = (
            "diffusion_models/minimax_h3_ref2va_pruned_fp8_scaled.safetensors"
            if is_ref
            else "diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors"
        )
        return repo, fname, "fp8"

    repo = nvfp4_repo or os.environ.get("H3_NVFP4_REPO", DEFAULT_NVFP4_REPO)
    fname = (
        "minimax_h3_ref2va_pruned_nvfp4.safetensors"
        if is_ref
        else "minimax_h3_fl2va_pruned_nvfp4.safetensors"
    )
    return repo, fname, "nvfp4"


def detect_hardware_profile(
    profile_override: str | None = None,
    *,
    cuda_available: bool | None = None,
    device_count: int | None = None,
    device_props_fn: Callable[[int], Any] | None = None,
    cuda_version: str | None = None,
    ram_gib: float | None = None,
    native_nvfp4_probe: Callable[[tuple[int, int], int], bool] | None = None,
) -> HardwareProfile:
    """Detect GPU/RAM topology and return the matching `HardwareProfile`."""
    requested = (profile_override or os.environ.get("H3_PROFILE", "auto")).strip().lower()
    ram = host_ram_gib() if ram_gib is None else float(ram_gib)
    evict_override = _env_bool("H3_EVICT_ON_PHASE_EXIT")
    evict = (ram < 44.0) if evict_override is None else evict_override
    mlp_override = _env_int("H3_MLP_CHUNK_TOKENS")
    tile_override = _env_int("H3_VAE_TILE_SIZE")
    cache_override = _env_bool("H3_CACHE_DIT")
    cache_enabled = False if cache_override is None else cache_override

    is_cuda = torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
    count = (torch.cuda.device_count() if is_cuda else 0) if device_count is None else int(device_count)
    if requested == "cpu" or not is_cuda or count <= 0:
        return HardwareProfile(
            name="cpu",
            devices=(torch.device("cpu"),),
            compute_dtype=torch.float32,
            attention_backend="native",
            use_native_nvfp4=False,
            evict_on_phase_exit=evict,
            keep_dit_resident=False,
            keep_conditioner_resident=False,
            allow_dual_dit_resident=ram >= 70.0,
            dit_split_block=None,
            qwen_split_layer=None,
            mlp_chunk_tokens=0 if mlp_override is None else mlp_override,
            vae_tile_size=512 if tile_override is None else tile_override,
            cache_dit_enabled=cache_enabled,
            host_ram_gib=ram,
            total_vram_gib=0.0,
            sm_capability=(0, 0),
            dit_quant=resolve_dit_quant(0.0),
        )

    props_fn = torch.cuda.get_device_properties if device_props_fn is None else device_props_fn
    parsed = [_parse_device_props(props_fn(i)) for i in range(count)]
    sm0, vram0 = parsed[0]
    total_vram = sum(mem for _, mem in parsed)
    cuda_major = _parse_cuda_major(torch.version.cuda if cuda_version is None else cuda_version)
    probe = _default_native_nvfp4_probe if native_nvfp4_probe is None else native_nvfp4_probe

    if requested == "auto":
        if count >= 2 and sm0 < (8, 0) and vram0 <= 17.5:
            name = "kaggle_t4x2"
        elif sm0 >= (10, 0) and vram0 >= 70.0:
            name = "colab_g4"
        elif sm0 == (8, 0) and vram0 <= 46.0:
            name = "colab_a100_40"
        elif sm0 == (8, 0):
            name = "colab_a100_80"
        elif sm0 == (8, 9) or (sm0 >= (8, 0) and vram0 <= 26.0):
            name = "colab_l4"
        else:
            name = "cuda_generic"
    else:
        name = requested

    profile_defaults: dict[str, dict[str, Any]] = {
        "kaggle_t4x2": {
            "num_gpus": min(2, count),
            "compute_dtype": torch.float16,
            "attention_backend": "_native_efficient",
            "keep_dit_resident": False,
            "keep_conditioner_resident": False,
            "dit_split_block": 22 if count >= 2 else None,
            "qwen_split_layer": 25 if count >= 2 else None,
            "mlp_chunk_tokens": 16384,
            "vae_tile_size": 256,
        },
        "colab_l4": {
            "num_gpus": 1,
            "compute_dtype": select_compute_dtype(sm0) if requested == "auto" else torch.bfloat16,
            "attention_backend": select_attention_backend(sm0) if requested == "auto" else "_native_cudnn",
            "keep_dit_resident": False,
            "keep_conditioner_resident": False,
            "dit_split_block": None,
            "qwen_split_layer": None,
            "mlp_chunk_tokens": 24576,
            "vae_tile_size": 384,
        },
        "colab_a100_40": {
            "num_gpus": 1,
            "compute_dtype": torch.bfloat16,
            "attention_backend": "_native_cudnn",
            "keep_dit_resident": True,
            "keep_conditioner_resident": False,
            "dit_split_block": None,
            "qwen_split_layer": None,
            "mlp_chunk_tokens": 0,
            "vae_tile_size": 512,
        },
        "colab_a100_80": {
            "num_gpus": 1,
            "compute_dtype": torch.bfloat16,
            "attention_backend": "_native_cudnn",
            "keep_dit_resident": True,
            "keep_conditioner_resident": True,
            "dit_split_block": None,
            "qwen_split_layer": None,
            "mlp_chunk_tokens": 0,
            "vae_tile_size": 512,
        },
        "colab_g4": {
            "num_gpus": 1,
            "compute_dtype": torch.bfloat16,
            "attention_backend": "_native_cudnn",
            "keep_dit_resident": True,
            "keep_conditioner_resident": True,
            "dit_split_block": None,
            "qwen_split_layer": None,
            "mlp_chunk_tokens": 0,
            "vae_tile_size": 512,
        },
    }

    if name in profile_defaults:
        spec = profile_defaults[name]
    elif name == "cuda_generic":
        spec = {
            "num_gpus": 1,
            "compute_dtype": select_compute_dtype(sm0),
            "attention_backend": select_attention_backend(sm0),
            "keep_dit_resident": vram0 >= 38.0,
            "keep_conditioner_resident": vram0 >= 70.0,
            "dit_split_block": None,
            "qwen_split_layer": None,
            "mlp_chunk_tokens": 0 if vram0 >= 38.0 else (16384 if sm0 < (8, 0) else 24576),
            "vae_tile_size": 512 if vram0 >= 38.0 else (256 if sm0 < (8, 0) else 384),
        }
    else:
        raise ValueError(f"Unknown H3 hardware profile: {name!r}")

    if requested == "kaggle_t4x2" and sm0 < (8, 0):
        spec["compute_dtype"] = torch.float16
        spec["attention_backend"] = "_native_efficient"
    elif requested == "auto" and sm0 < (8, 0):
        spec["compute_dtype"] = torch.float16
        spec["attention_backend"] = "_native_efficient"

    devices = tuple(torch.device(f"cuda:{i}") for i in range(spec["num_gpus"]))
    active_vram = sum(parsed[i][1] for i in range(spec["num_gpus"]))
    use_native_nvfp4 = bool(sm0 >= (10, 0) and cuda_major >= 13 and probe(sm0, cuda_major))
    dit_quant = resolve_dit_quant(vram0)

    return HardwareProfile(
        name=name,
        devices=devices,
        compute_dtype=spec["compute_dtype"],
        attention_backend=spec["attention_backend"],
        use_native_nvfp4=use_native_nvfp4,
        evict_on_phase_exit=evict,
        keep_dit_resident=spec["keep_dit_resident"],
        keep_conditioner_resident=spec["keep_conditioner_resident"],
        allow_dual_dit_resident=bool(active_vram >= 65.0 or total_vram >= 65.0 or ram >= 70.0),
        dit_split_block=spec["dit_split_block"],
        qwen_split_layer=spec["qwen_split_layer"],
        mlp_chunk_tokens=spec["mlp_chunk_tokens"] if mlp_override is None else mlp_override,
        vae_tile_size=spec["vae_tile_size"] if tile_override is None else tile_override,
        cache_dit_enabled=cache_enabled,
        host_ram_gib=ram,
        total_vram_gib=active_vram if active_vram > 0 else total_vram,
        sm_capability=sm0,
        dit_quant=dit_quant,
    )


def format_profile_summary(profile: HardwareProfile) -> str:
    """Return a concise human-readable hardware summary for `/status` and logs."""
    devs = ", ".join(str(d) for d in profile.devices)
    dtype_name = str(profile.compute_dtype).removeprefix("torch.")
    dit_quant = getattr(profile, "dit_quant", "nvfp4")
    if dit_quant == "fp8":
        quant_mode = f"Q8/fp8-scaled ({dtype_name})"
    else:
        quant_mode = "Q4/native-W4A4" if profile.use_native_nvfp4 else f"Q4/portable-{dtype_name}"
    split_parts = []
    if profile.dit_split_block is not None:
        split_parts.append(f"dit@{profile.dit_split_block}")
    if profile.qwen_split_layer is not None:
        split_parts.append(f"qwen@{profile.qwen_split_layer}")
    split_info = f" · split {'/'.join(split_parts)}" if split_parts else ""
    residency = "evict" if profile.evict_on_phase_exit else ("gpu-resident" if profile.keep_conditioner_resident else "cpu-swap")
    return (
        f"profile `{profile.name}` ({devs}) · {quant_mode} · "
        f"attn `{profile.attention_backend}` · {residency}{split_info}"
    )


def resolve_nvfp4_file(repo_id: str, filename: str) -> str:
    """Resolve a single file path from local disk or Hugging Face Hub cache."""
    if os.path.isfile(repo_id):
        return repo_id
    if os.path.isdir(repo_id):
        local_path = os.path.join(repo_id, filename)
        if os.path.isfile(local_path):
            return local_path
    if os.path.isfile(filename):
        return filename
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename)


def ensure_config_snapshot(
    repo_id: str = DEFAULT_CONFIG_REPO,
    include_text_encoder: bool = True,
) -> str:
    """Download lightweight JSON/tokenizer configs (~13 MB), never safetensors weights."""
    from huggingface_hub import snapshot_download

    allow = list(_CONFIG_CORE_PATTERNS)
    if include_text_encoder:
        allow.extend(_CONFIG_TEXT_PATTERNS)
    return snapshot_download(
        repo_id=repo_id,
        allow_patterns=allow,
        ignore_patterns=list(_CONFIG_IGNORE_PATTERNS),
    )


def move_module_to_devices(
    module: Any,
    devices: tuple[torch.device, ...],
    *,
    dit_split_block: int | None = None,
    qwen_split_layer: int | None = None,
) -> Any:
    """Place `module` across `devices`, delegating to `.to_devices()` when supported."""
    if module is None:
        return None
    if hasattr(module, "to_devices"):
        split = dit_split_block if dit_split_block is not None else qwen_split_layer
        module.to_devices(devices, split_block=split)
        return module
    if hasattr(module, "to"):
        module.to(devices[0])
    return module


def _release_memory(clear_cuda: bool = True) -> None:
    gc.collect()
    if clear_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _park_cpu(obj: Any) -> None:
    if obj is None:
        return
    if isinstance(obj, tuple):
        for item in obj:
            if hasattr(item, "to"):
                item.to("cpu")
        return
    if hasattr(obj, "to"):
        obj.to("cpu")


class StageSwapManager:
    """Coordinates phase loading, CPU offloading, and low-RAM eviction across all 4 phases."""

    def __init__(
        self,
        profile: HardwareProfile,
        *,
        load_conditioner_fn: Callable[[], Any] | None = None,
        load_dit_fn: Callable[[str], Any] | None = None,
        load_video_vae_fn: Callable[[], Any] | None = None,
        load_audio_vae_fn: Callable[[], Any] | None = None,
    ) -> None:
        self.profile = profile
        self._load_conditioner_fn = load_conditioner_fn
        self._load_dit_fn = load_dit_fn
        self._load_video_vae_fn = load_video_vae_fn
        self._load_audio_vae_fn = load_audio_vae_fn
        self._lock = threading.RLock()

        self._conditioner: Any = None
        self._dits: dict[str, Any] = {}
        self._active_dit_mode: str | None = None
        self._video_vae: Any = None
        self._audio_vae: Any = None

    def _evict_non_conditioner(self) -> None:
        changed = bool(self._dits or self._video_vae is not None or self._audio_vae is not None)
        self._dits.clear()
        self._active_dit_mode = None
        self._video_vae = None
        self._audio_vae = None
        if changed:
            _release_memory()

    def _evict_non_dit(self) -> None:
        changed = bool(self._conditioner is not None or self._video_vae is not None or self._audio_vae is not None)
        self._conditioner = None
        self._video_vae = None
        self._audio_vae = None
        if changed:
            _release_memory()

    def _evict_non_vaes(self) -> None:
        changed = bool(self._conditioner is not None or self._dits)
        self._conditioner = None
        self._dits.clear()
        self._active_dit_mode = None
        if changed:
            _release_memory()

    def _place_conditioner(self, cond: Any) -> Any:
        target = cond[0] if isinstance(cond, tuple) else cond
        move_module_to_devices(
            target,
            self.profile.devices,
            qwen_split_layer=self.profile.qwen_split_layer,
        )
        return cond

    def acquire_conditioner(self) -> Any:
        """Return `(model, processor, tokenizer)` placed on active GPU(s) for Phase 1."""
        with self._lock:
            if self.profile.evict_on_phase_exit:
                self._evict_non_conditioner()
            elif not self.profile.keep_dit_resident:
                for dit in self._dits.values():
                    _park_cpu(dit)
                _park_cpu(self._video_vae)
                _park_cpu(self._audio_vae)
                _release_memory()
            if self._conditioner is None:
                if self._load_conditioner_fn is None:
                    raise RuntimeError("No load_conditioner_fn configured on StageSwapManager")
                self._conditioner = self._load_conditioner_fn()
            return self._place_conditioner(self._conditioner)

    def release_conditioner(self) -> None:
        """Evict (low-RAM) or CPU-park the conditioner when Phase 1 finishes."""
        with self._lock:
            if self._conditioner is None:
                return
            if self.profile.evict_on_phase_exit:
                self._conditioner = None
                _release_memory()
            elif not self.profile.keep_conditioner_resident:
                _park_cpu(self._conditioner)
                _release_memory()

    def acquire_vaes_for_encode(self, need_audio: bool = False) -> tuple[Any, Any]:
        """Load/place Video VAE (and optional Audio VAE) for Phase 2A encoding."""
        with self._lock:
            if self.profile.evict_on_phase_exit:
                self._evict_non_vaes()
            if self._video_vae is None:
                if self._load_video_vae_fn is None:
                    raise RuntimeError("No load_video_vae_fn configured on StageSwapManager")
                self._video_vae = self._load_video_vae_fn()
            move_module_to_devices(self._video_vae, (self.profile.devices[0],))

            if need_audio:
                if self._audio_vae is None:
                    if self._load_audio_vae_fn is None:
                        raise RuntimeError("No load_audio_vae_fn configured on StageSwapManager")
                    self._audio_vae = self._load_audio_vae_fn()
                move_module_to_devices(self._audio_vae, (self.profile.devices[0],))
            return self._video_vae, (self._audio_vae if need_audio else None)

    def acquire_dit(self, mode: str = "basic", *, requested_lora: str | None = None) -> Any:
        """Load/place the DiT for `mode` (`basic` or `reference`) without exceeding memory limits."""
        if mode not in ("basic", "reference"):
            raise ValueError(f"Unsupported DiT mode: {mode!r}")
        with self._lock:
            if self.profile.evict_on_phase_exit:
                self._evict_non_dit()
            elif not self.profile.keep_dit_resident:
                _park_cpu(self._video_vae)
                _park_cpu(self._audio_vae)
                if not self.profile.keep_conditioner_resident:
                    _park_cpu(self._conditioner)
                _release_memory()

            other = "reference" if mode == "basic" else "basic"
            if other in self._dits:
                if not self.profile.allow_dual_dit_resident:
                    del self._dits[other]
                    if self._active_dit_mode == other:
                        self._active_dit_mode = None
                    _release_memory()
                elif 0.0 < self.profile.total_vram_gib < 65.0:
                    _park_cpu(self._dits[other])
                    _release_memory()

            if mode not in self._dits:
                if self._load_dit_fn is None:
                    raise RuntimeError("No load_dit_fn configured on StageSwapManager")
                params = inspect.signature(self._load_dit_fn).parameters
                accepts_lora = "requested_lora" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
                self._dits[mode] = (
                    self._load_dit_fn(mode, requested_lora=requested_lora)
                    if accepts_lora
                    else self._load_dit_fn(mode)
                )

            dit = self._dits[mode]
            move_module_to_devices(dit, self.profile.devices, dit_split_block=self.profile.dit_split_block)
            self._active_dit_mode = mode
            return dit

    def release_dit(self) -> None:
        """Evict or CPU-offload active DiTs after Phase 2B denoising."""
        with self._lock:
            if not self._dits:
                return
            if self.profile.evict_on_phase_exit:
                self._dits.clear()
                self._active_dit_mode = None
                _release_memory()
            elif not self.profile.keep_dit_resident:
                for dit in self._dits.values():
                    _park_cpu(dit)
                _release_memory()

    def acquire_vaes_for_decode(self) -> tuple[Any, Any]:
        """Load/place both Video VAE and Audio VAE for Phase 3 decoding."""
        with self._lock:
            if self.profile.evict_on_phase_exit:
                self._evict_non_vaes()
            if self._video_vae is None:
                if self._load_video_vae_fn is None:
                    raise RuntimeError("No load_video_vae_fn configured on StageSwapManager")
                self._video_vae = self._load_video_vae_fn()
            if self._audio_vae is None:
                if self._load_audio_vae_fn is None:
                    raise RuntimeError("No load_audio_vae_fn configured on StageSwapManager")
                self._audio_vae = self._load_audio_vae_fn()
            move_module_to_devices(self._video_vae, (self.profile.devices[0],))
            move_module_to_devices(self._audio_vae, (self.profile.devices[0],))
            return self._video_vae, self._audio_vae

    def release_vaes(self) -> None:
        """Evict or CPU-park VAEs depending on profile residency policy."""
        with self._lock:
            if self._video_vae is None and self._audio_vae is None:
                return
            if self.profile.evict_on_phase_exit:
                self._video_vae = None
                self._audio_vae = None
                _release_memory()
            elif not self.profile.keep_dit_resident:
                _park_cpu(self._video_vae)
                _park_cpu(self._audio_vae)
                _release_memory()

    def release_vaes_for_encode(self) -> None:
        """Alias for `release_vaes()` after Phase 2A encoding."""
        self.release_vaes()

    def unload_all(self) -> None:
        """Free every staged component from GPU and host memory."""
        with self._lock:
            self._conditioner = None
            self._dits.clear()
            self._active_dit_mode = None
            self._video_vae = None
            self._audio_vae = None
            _release_memory()
