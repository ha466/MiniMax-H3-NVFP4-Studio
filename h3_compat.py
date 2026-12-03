"""Cross-platform environment compatibility helpers for MiniMax-H3.

Provides safe Hugging Face ZeroGPU gating (pass-through on Kaggle, Colab, and
local Windows/Linux), Gradio share defaults, Linux-guarded NCII startup checks,
and reliable host RAM probing.
"""
from __future__ import annotations

import ctypes
import os
import sys
from typing import Any, Callable, TypeVar

_F = TypeVar("_F", bound=Callable[..., Any])
_TRUTHY = frozenset({"1", "t", "true", "yes", "on"})
_FALSY = frozenset({"0", "f", "false", "no", "off"})


def env_bool(name: str) -> bool | None:
    """Parse an optional boolean environment variable (`1/true/yes/on` vs `0/false/no/off`)."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in _TRUTHY:
        return True
    if val in _FALSY:
        return False
    return None


def env_flag(name: str, default: bool = False) -> bool:
    """Return boolean environment flag with an explicit default."""
    parsed = env_bool(name)
    return default if parsed is None else parsed


_env_bool = env_bool


def _spaces_active(spaces_mod: object) -> bool:
    cfg = getattr(getattr(spaces_mod, "config", None), "Config", None)
    if cfg is not None and hasattr(cfg, "zero_gpu"):
        if bool(cfg.zero_gpu):
            return True
        return bool(_env_bool("ZEROGPU_V2")) or os.path.exists("/var/run/spaces")
    return hasattr(spaces_mod, "GPU")


def is_zerogpu_runtime() -> bool:
    """Return True only when running inside an active HF ZeroGPU Space."""
    if _env_bool("H3_DISABLE_SPACES"):
        return False
    if not os.environ.get("SPACE_ID"):
        return False
    has_daemon = (
        bool(_env_bool("SPACES_ZERO_GPU"))
        or bool(_env_bool("ZEROGPU_V2"))
        or bool(os.environ.get("SPACES_ZERO_DEVICE_API_URL"))
        or os.path.exists("/var/run/spaces")
    )
    if not has_daemon:
        return False
    try:
        import spaces
    except (ImportError, AssertionError, RuntimeError):
        return False
    return _spaces_active(spaces)


def gpu_task(duration: Any = None, size: Any = None) -> Callable[[_F], _F]:
    """Wrap `spaces.GPU` on active ZeroGPU Spaces, or act as a no-op decorator."""
    if callable(duration) and size is None:
        fn = duration
        if is_zerogpu_runtime():
            import spaces

            return spaces.GPU(fn)
        return fn

    def _decorator(fn: _F) -> _F:
        if not is_zerogpu_runtime():
            return fn
        import spaces

        kwargs: dict[str, Any] = {}
        if duration is not None:
            kwargs["duration"] = duration
        if size is not None:
            kwargs["size"] = size
        return spaces.GPU(**kwargs)(fn)

    return _decorator


def is_colab_or_kaggle() -> tuple[bool, bool]:
    """Return `(is_colab, is_kaggle)` based on runtime markers."""
    is_colab = (
        "COLAB_RELEASE_TAG" in os.environ
        or "COLAB_GPU" in os.environ
        or "google.colab" in sys.modules
    )
    is_kaggle = (
        "KAGGLE_KERNEL_RUN_TYPE" in os.environ
        or os.path.exists("/kaggle/working")
    )
    return is_colab, is_kaggle


def should_share_gradio() -> bool:
    """Return True on Colab/Kaggle unless overridden by `H3_GRADIO_SHARE`."""
    override = _env_bool("H3_GRADIO_SHARE")
    if override is not None:
        return override
    is_colab, is_kaggle = is_colab_or_kaggle()
    return is_colab or is_kaggle


def should_enable_ncii_guard() -> bool:
    """Enable `ncii_guard` only on Linux when `H3_NCII_GUARD=1`."""
    return sys.platform.startswith("linux") and bool(_env_bool("H3_NCII_GUARD"))


def host_ram_gib() -> float:
    """Return total physical host RAM in GiB across Linux, Windows, and test overrides."""
    override = os.environ.get("H3_HOST_RAM_GIB")
    if override is not None and override.strip():
        try:
            val = float(override)
            if val > 0.0:
                return val
        except ValueError:
            pass

    if os.name == "nt":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullTotalPhys) / (1024.0 ** 3)
        except Exception:
            pass

    if hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if page_size > 0 and phys_pages > 0:
                return float(page_size * phys_pages) / (1024.0 ** 3)
        except (ValueError, OSError):
            pass

    if os.path.exists("/proc/meminfo"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return float(kb) / (1024.0 ** 2)
        except OSError:
            pass

    try:
        import psutil

        return float(psutil.virtual_memory().total) / (1024.0 ** 3)
    except Exception:
        return 0.0
