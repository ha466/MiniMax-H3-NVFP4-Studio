"""Portable NVFP4 bitwise dequantization, RoPE/RMSNorm ops, and H3 layer primitives."""
from __future__ import annotations

import json
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_compat import env_flag as _env_flag

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_E2M1_LUT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_TRITON_DEQUANT_DISABLED = False


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _comfy_kitchen_cuda_ready(device: torch.device | int | None = None) -> bool:
    """Return True only if SM >= 10.0, CUDA >= 13, and comfy_kitchen CUDA backend is enabled."""
    if not torch.cuda.is_available():
        return False
    try:
        cap = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    cuda_ver = getattr(torch.version, "cuda", None) or "0.0"
    try:
        cuda_major = int(str(cuda_ver).split(".")[0])
    except ValueError:
        return False
    if cap < (10, 0) or cuda_major < 13:
        return False
    try:
        import comfy_kitchen as ck
        from comfy_kitchen.registry import registry
    except Exception:
        return False
    return bool(
        registry.is_enabled("cuda")
        and registry.is_available("cuda")
        and hasattr(ck, "scaled_mm_nvfp4")
        and hasattr(ck, "quantize_nvfp4")
    )


def has_blackwell_w4a4(
    device: torch.device | int | None = None,
    *,
    cuda_available: bool | None = None,
    device_capability_fn: Callable[[Any], tuple[int, int]] | None = None,
    cuda_version: str | None = None,
    ck_probe_fn: Callable[[], bool] | None = None,
) -> bool:
    """Strictly gate native W4A4 NVFP4 execution to Blackwell (SM >= 10.0) + CUDA >= 13."""
    is_cuda = torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
    if not is_cuda:
        return False
    cap_fn = torch.cuda.get_device_capability if device_capability_fn is None else device_capability_fn
    try:
        cap = cap_fn(device)
    except Exception:
        return False
    ver = (getattr(torch.version, "cuda", None) or "0.0") if cuda_version is None else cuda_version
    try:
        cuda_major = int(str(ver).split(".")[0])
    except ValueError:
        return False
    if cap < (10, 0) or cuda_major < 13:
        return False
    probe = (lambda: _comfy_kitchen_cuda_ready(device)) if ck_probe_fn is None else ck_probe_fn
    return bool(probe())


def to_blocked_u8(matrix: torch.Tensor, flatten: bool = False) -> torch.Tensor:
    """Rearrange a 2D `(num_rows, num_cols)` tensor into cuBLAS 128x4 swizzled layout."""
    rows, cols = matrix.shape
    n_row_blocks = _ceil_div(rows, 128)
    n_col_blocks = _ceil_div(cols, 4)
    padded_rows = n_row_blocks * 128
    padded_cols = n_col_blocks * 4
    padded = matrix
    if (rows, cols) != (padded_rows, padded_cols):
        padded = torch.zeros((padded_rows, padded_cols), device=matrix.device, dtype=matrix.dtype)
        padded[:rows, :cols] = matrix
    blocks = padded.view(n_row_blocks, 128, n_col_blocks, 4).permute(0, 2, 1, 3)
    rearranged = blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)
    if flatten:
        return rearranged.flatten()
    return rearranged.reshape(padded_rows, padded_cols).contiguous()


def from_blocked_u8(blocked: torch.Tensor, num_rows: int, num_cols: int) -> torch.Tensor:
    """Reverse cuBLAS 128x4 tiled scale layout back to contiguous `(num_rows, num_cols)` uint8."""
    u8 = blocked if blocked.dtype == torch.uint8 else blocked.view(torch.uint8)
    n_row_blocks = _ceil_div(num_rows, 128)
    n_col_blocks = _ceil_div(num_cols, 4)
    padded_rows = n_row_blocks * 128
    padded_cols = n_col_blocks * 4
    step1 = u8.reshape(-1, 32, 16)
    step2 = step1.reshape(-1, 32, 4, 4).transpose(1, 2)
    step3 = step2.reshape(n_row_blocks, n_col_blocks, 4, 32, 4)
    step4 = step3.reshape(n_row_blocks, n_col_blocks, 128, 4)
    step5 = step4.permute(0, 2, 1, 3)
    unblocked = step5.reshape(padded_rows, padded_cols)
    return unblocked[:num_rows, :num_cols].contiguous()


def e2m1_lut(device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    """Return cached 16-entry FP4 E2M1 value lookup table on `(device, dtype)`."""
    dev = torch.device(device)
    key = (str(dev), dtype)
    lut = _E2M1_LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(_E2M1_VALUES, device=dev, dtype=dtype)
        _E2M1_LUT_CACHE[key] = lut
    return lut


def _fp8_e4m3fn_u8_to_f32(u8: torch.Tensor) -> torch.Tensor:
    """Decode uint8 OCP FP8 E4M3FN bytes to float32, bit-exact across CPU and older GPUs."""
    try:
        return u8.view(torch.float8_e4m3fn).to(torch.float32)
    except Exception:
        s_u32 = u8.to(torch.int32)
        s_sign = (s_u32 & 0x80) << 24
        s_exp = (s_u32 >> 3) & 0xF
        s_man = s_u32 & 0x7
        normal = (s_sign | ((s_exp + 120) << 23) | (s_man << 20)).view(torch.float32)
        sub = s_man.to(torch.float32) * (1.0 / 512.0)
        sub = torch.where((s_u32 & 0x80) != 0, -sub, sub)
        res = torch.where(s_exp == 0, sub, normal)
        return torch.where((s_exp == 15) & (s_man == 7), torch.full_like(res, float("nan")), res)


if HAS_TRITON:
    @triton.jit
    def _decode_e2m1_u32(n):
        sign = (n & 8) << 28
        em = n & 7
        zero_bits = em & 0
        mag = tl.where(
            em == 0,
            zero_bits,
            tl.where(
                em == 1,
                126 << 23,
                ((126 + (em >> 1)) << 23) | ((em & 1) << 22),
            ),
        )
        return (sign | mag).cast(tl.float32, bitcast=True)

    @triton.jit
    def _decode_fp8_e4m3fn_u32(s_u32):
        s_sign = (s_u32 & 0x80) << 24
        s_exp = (s_u32 >> 3) & 0xF
        s_man = s_u32 & 0x7
        s_norm = (s_sign | ((s_exp + 120) << 23) | (s_man << 20)).cast(tl.float32, bitcast=True)
        s_sub = s_man.to(tl.float32) * (1.0 / 512.0)
        s_sub = tl.where((s_u32 & 0x80) != 0, -s_sub, s_sub)
        s_f32 = tl.where(s_exp == 0, s_sub, s_norm)
        nan_f32 = tl.zeros(s_f32.shape, dtype=tl.float32) + float("nan")
        return tl.where((s_exp == 15) & (s_man == 7), nan_f32, s_f32)

    @triton.jit
    def _triton_dequant_nvfp4_kernel(
        qweight_ptr,
        scale_ptr,
        scale2_ptr,
        out_ptr,
        total_groups,
        BLOCK_GROUPS: tl.constexpr,
    ):
        """Zero-PTX pure-bitwise NVFP4 E2M1 + FP8 E4M3FN dequantizer (SM >= 7.0)."""
        pid = tl.program_id(0)
        g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_offs < total_groups

        global_scale = tl.load(scale2_ptr).to(tl.float32)
        s_u32 = tl.load(scale_ptr + g_offs, mask=g_mask, other=0).to(tl.uint32)
        total_scale = _decode_fp8_e4m3fn_u32(s_u32) * global_scale

        byte_offs = g_offs[:, None] * 8 + tl.arange(0, 8)[None, :]
        packed = tl.load(qweight_ptr + byte_offs, mask=g_mask[:, None], other=0).to(tl.uint32)
        hi = (packed >> 4) & 0xF
        lo = packed & 0xF

        w_even = (_decode_e2m1_u32(hi) * total_scale[:, None]).to(out_ptr.dtype.element_ty)
        w_odd = (_decode_e2m1_u32(lo) * total_scale[:, None]).to(out_ptr.dtype.element_ty)

        out_base = g_offs[:, None] * 16 + tl.arange(0, 8)[None, :] * 2
        tl.store(out_ptr + out_base, w_even, mask=g_mask[:, None])
        tl.store(out_ptr + out_base + 1, w_odd, mask=g_mask[:, None])


def dequantize_nvfp4_linear_weight(
    qweight_u8: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    out_features: int,
    in_features: int,
    dtype: torch.dtype,
    *,
    unswizzled: bool = True,
    use_triton: bool = True,
) -> torch.Tensor:
    """Dequantize packed `hi_first=True` NVFP4 weight `[out, in // 2]` to `(out, in)`."""
    global _TRITON_DEQUANT_DISABLED

    if out_features == 0 or in_features == 0:
        return torch.empty((out_features, in_features), device=qweight_u8.device, dtype=dtype)
    if in_features % 16 != 0:
        raise ValueError(f"NVFP4 in_features must be divisible by 16, got {in_features}")

    num_groups = in_features // 16
    qw = qweight_u8[:out_features, : (in_features // 2)].contiguous()
    if unswizzled:
        scale_u8 = (
            weight_scale if weight_scale.dtype == torch.uint8 else weight_scale.view(torch.uint8)
        )[:out_features, :num_groups].contiguous()
    else:
        scale_u8 = from_blocked_u8(weight_scale, out_features, num_groups)

    if (
        use_triton
        and HAS_TRITON
        and not _TRITON_DEQUANT_DISABLED
        and qw.is_cuda
        and qw.shape == (out_features, in_features // 2)
        and scale_u8.shape == (out_features, num_groups)
    ):
        try:
            out = torch.empty((out_features, in_features), device=qw.device, dtype=dtype)
            scale2 = weight_scale_2.to(device=qw.device, dtype=torch.float32).reshape(1)
            total_groups = out_features * num_groups
            block_groups = 64
            grid = (_ceil_div(total_groups, block_groups),)
            _triton_dequant_nvfp4_kernel[grid](
                qw, scale_u8, scale2, out, total_groups, BLOCK_GROUPS=block_groups
            )
            return out
        except Exception:
            _TRITON_DEQUANT_DISABLED = True

    lut = e2m1_lut(qw.device, torch.float32)
    scale2_f32 = weight_scale_2.to(device=qw.device, dtype=torch.float32).reshape(())
    out = torch.empty((out_features, in_features), device=qw.device, dtype=dtype)
    row_chunk = 4096 if out_features > 4096 else out_features
    for start in range(0, out_features, row_chunk):
        stop = min(start + row_chunk, out_features)
        chunk_qw = qw[start:stop]
        hi = (chunk_qw >> 4).to(torch.long)
        lo = (chunk_qw & 0x0F).to(torch.long)
        idx = torch.stack((hi, lo), dim=-1).reshape(stop - start, in_features)
        vals_f32 = lut[idx].view(stop - start, num_groups, 16)
        total_scale = _fp8_e4m3fn_u8_to_f32(scale_u8[start:stop]) * scale2_f32
        out[start:stop] = (vals_f32 * total_scale.unsqueeze(-1)).reshape(stop - start, in_features).to(dtype)
    return out


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, epsilon: float) -> torch.Tensor:
    w = weight.to(device=x.device, dtype=x.dtype) if (weight is not None and (weight.dtype != x.dtype or weight.device != x.device)) else weight
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.shape[-1],), weight=w, eps=epsilon)
    variance = x.float().pow(2).mean(-1, keepdim=True)
    normed = (x.float() * torch.rsqrt(variance + epsilon)).to(x.dtype)
    return normed if w is None else normed * w


def _broadcast_cos_sin(
    cos: torch.Tensor, sin: torch.Tensor, x_rot: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    half = x_rot.shape[-1] // 2
    if cos.shape[-1] == 2 * half:
        cos = cos[..., :half]
        sin = sin[..., :half]
    if cos.ndim == 2:
        cos = cos[None, :, None, :]
        sin = sin[None, :, None, :]
    elif cos.ndim == 3:
        cos = cos[:, :, None, :]
        sin = sin[:, :, None, :]
    return cos.to(device=x_rot.device, dtype=x_rot.dtype), sin.to(device=x_rot.device, dtype=x_rot.dtype)


def _unpack_rope_args(
    cos: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
    sin: torch.Tensor | None,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    epsilon: float,
    rot_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, int]:
    """Accept either `(cos, sin, qw, kw, eps, rot_dim)` or `((cos, sin) / freqs_cis, qw, kw, eps, rot_dim)`."""
    if isinstance(cos, (tuple, list)):
        c_t, s_t = cos[0], cos[1]
        if sin is not None:
            actual_qw = sin
            actual_kw = q_weight
            actual_eps = float(k_weight) if k_weight is not None else float(epsilon)
            actual_rot = int(epsilon) if (k_weight is not None and isinstance(epsilon, int) and not isinstance(epsilon, bool)) else int(rot_dim)
            return c_t, s_t, actual_qw, actual_kw, actual_eps, actual_rot
        return c_t, s_t, q_weight, k_weight, float(epsilon), int(rot_dim)

    if isinstance(cos, torch.Tensor) and cos.ndim >= 3 and cos.shape[-2:] == (2, 2):
        freqs_cis = cos
        c_t = freqs_cis[..., 0, 0]
        s_t = freqs_cis[..., 1, 0]
        if sin is not None:
            actual_qw = sin
            actual_kw = q_weight
            actual_eps = float(k_weight) if k_weight is not None else float(epsilon)
            actual_rot = int(epsilon) if (k_weight is not None and isinstance(epsilon, int) and not isinstance(epsilon, bool)) else int(rot_dim)
            return c_t, s_t, actual_qw, actual_kw, actual_eps, actual_rot
        return c_t, s_t, q_weight, k_weight, float(epsilon), int(rot_dim)

    if sin is None:
        raise ValueError("`sin` must be provided when `cos` is a cosine tensor")
    return cos, sin, q_weight, k_weight, float(epsilon), int(rot_dim)


def _apply_rms_rope1(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
    rot_dim: int,
) -> torch.Tensor:
    normed = _rms_norm(x, weight, epsilon)
    actual_rot = x.shape[-1] if rot_dim <= 0 else rot_dim
    x_rot = normed[..., :actual_rot]
    c, s = _broadcast_cos_sin(cos, sin, x_rot)
    x1, x2 = x_rot.chunk(2, dim=-1)
    rotated = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
    if actual_rot == x.shape[-1]:
        return rotated
    return torch.cat((rotated, normed[..., actual_rot:]), dim=-1)


def portable_rms_rope_split_half_(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
    sin: torch.Tensor | None = None,
    q_weight: torch.Tensor | None = None,
    k_weight: torch.Tensor | None = None,
    epsilon: float = 1e-5,
    rot_dim: int = 96,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply per-head RMSNorm and split-half partial RoPE across `q` and `k`."""
    c_t, s_t, qw, kw, eps, rdim = _unpack_rope_args(cos, sin, q_weight, k_weight, epsilon, rot_dim)
    if kw is None:
        kw = qw
    q_out = _apply_rms_rope1(q, c_t, s_t, qw, eps, rdim)
    k_out = _apply_rms_rope1(k, c_t, s_t, kw, eps, rdim)
    if not torch.is_grad_enabled():
        q.copy_(q_out)
        k.copy_(k_out)
        return q, k
    return q_out, k_out


def blackwell_rms_rope_split_half_(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    epsilon: float = 1e-5,
    rot_dim: int = 96,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch RMSNorm + split-half RoPE to `comfy_kitchen` on Blackwell CUDA 13."""
    import comfy_kitchen as ck

    ck.rms_rope_split_half_(q, k, freqs_cis, q_weight, k_weight, epsilon, rot_dim=rot_dim)
    return q, k


def _safe_open_keys(handle: Any, available_keys: set[str] | frozenset[str] | None) -> set[str] | frozenset[str]:
    return set(handle.keys()) if available_keys is None else available_keys


class H3Linear(nn.Module):
    """Unified linear layer supporting NVFP4 (Blackwell W4A4 or portable dequant) and dense weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        use_native_nvfp4: bool = False,
        upcast_fp32: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.has_bias_flag = bool(bias)
        self.use_native_nvfp4 = bool(use_native_nvfp4)
        self.upcast_fp32 = bool(upcast_fp32)
        self.full_precision_matrix_mult = False
        self.scale_unswizzled = True
        self.quant_format = "dense"

        self.register_buffer("qweight", None, persistent=True)
        self.register_buffer("weight_scale", None, persistent=True)
        self.register_buffer("weight_scale_2", None, persistent=True)
        self.register_buffer("weight", None, persistent=True)
        self.register_buffer("bias", None, persistent=True)
        self.register_buffer("pre_quant_scale", None, persistent=True)
        self._lora_branches: list[tuple[torch.Tensor, torch.Tensor, float, tuple[int, int] | None]] = []

    @property
    def logical_shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def target_device(self) -> torch.device:
        for buf in (self.qweight, self.weight, self.bias):
            if buf is not None:
                return buf.device
        return torch.device("cpu")

    def clear_loras(self) -> None:
        self._lora_branches.clear()

    def add_lora_branch(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale: float,
        out_slice: tuple[int, int] | None = None,
    ) -> None:
        """Attach an activation-space LoRA branch `(A, B, scale, out_slice)` pinned to this layer's device."""
        self._lora_branches.append((a, b, float(scale), out_slice))

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> H3Linear:
        cur_dev = self.target_device
        probe_f32 = fn(torch.empty((), dtype=torch.float32, device=cur_dev))
        probe_f16 = fn(torch.empty((), dtype=torch.float16, device=cur_dev))
        target_dev = probe_f32.device
        is_dtype_cast = (probe_f32.dtype != torch.float32) or (probe_f16.dtype != torch.float16)
        cast_dtype = probe_f32.dtype if probe_f32.dtype != torch.float32 else probe_f16.dtype

        if not is_dtype_cast:
            super()._apply(fn)
        else:
            for name in ("qweight", "weight_scale", "weight_scale_2"):
                buf = self._buffers.get(name)
                if buf is not None:
                    self._buffers[name] = buf.to(device=target_dev)
            if self.pre_quant_scale is not None:
                self._buffers["pre_quant_scale"] = fn(self.pre_quant_scale)
            for name in ("weight", "bias"):
                buf = self._buffers.get(name)
                if buf is not None:
                    self._buffers[name] = buf.to(device=target_dev) if self.upcast_fp32 else fn(buf)

        if self._lora_branches:
            branch_dtype = cast_dtype if (is_dtype_cast and not self.upcast_fp32) else None
            self._lora_branches = [
                (
                    a.to(device=target_dev, dtype=branch_dtype) if branch_dtype is not None else a.to(device=target_dev),
                    b.to(device=target_dev, dtype=branch_dtype) if branch_dtype is not None else b.to(device=target_dev),
                    scale,
                    out_slice,
                )
                for a, b, scale, out_slice in self._lora_branches
            ]
        return self

    def load_from_safe_open(
        self,
        handle: Any,
        prefix: str,
        device: torch.device | str,
        compute_dtype: torch.dtype,
        *,
        use_native_nvfp4: bool | None = None,
        bias_dtype: torch.dtype | None = None,
        upcast_fp32: bool | None = None,
        available_keys: set[str] | frozenset[str] | None = None,
    ) -> None:
        """Stream one linear module directly from `safe_open` onto `device`."""
        keys = _safe_open_keys(handle, available_keys)
        dev = torch.device(device)
        native = self.use_native_nvfp4 if use_native_nvfp4 is None else bool(use_native_nvfp4)
        fp32 = self.upcast_fp32 if upcast_fp32 is None else bool(upcast_fp32)
        self.use_native_nvfp4 = native
        self.upcast_fp32 = fp32

        cq_key = f"{prefix}.comfy_quant"
        quant_cfg: dict[str, Any] = {}
        if cq_key in keys:
            raw_cq = handle.get_tensor(cq_key)
            quant_cfg = json.loads(bytes(raw_cq.tolist()).decode("utf-8"))
            self.full_precision_matrix_mult = bool(quant_cfg.get("full_precision_matrix_mult", False))
        else:
            self.full_precision_matrix_mult = False
        quant_fmt = str(quant_cfg.get("format", "")).lower()

        if quant_cfg.get("convrot") or "int8" in quant_fmt:
            raise ValueError(
                f"Unsupported ConvRot/INT8 checkpoint layer '{prefix}' ({quant_fmt or 'int8'}). "
                "Use `pruned_fp8_scaled` (8-bit FP8) or `pruned_nvfp4` (4-bit NVFP4)."
            )

        pqs_key = f"{prefix}.pre_quant_scale"
        if pqs_key in keys:
            self.pre_quant_scale = handle.get_tensor(pqs_key).to(device=dev, dtype=compute_dtype)
        else:
            self.pre_quant_scale = None

        b_key = f"{prefix}.bias"
        if b_key in keys:
            b_dtype = torch.float32 if fp32 else (bias_dtype or compute_dtype)
            self.bias = handle.get_tensor(b_key).to(device=dev, dtype=b_dtype)
        else:
            self.bias = None

        ws_key = f"{prefix}.weight_scale"
        ws2_key = f"{prefix}.weight_scale_2"
        if ws_key in keys:
            qw = handle.get_tensor(f"{prefix}.weight").to(device=dev)
            ws = handle.get_tensor(ws_key).to(device=dev)
            is_fp8 = quant_fmt == "float8_e4m3fn" or (
                ws2_key not in keys and str(qw.dtype).endswith("float8_e4m3fn")
            )
            if is_fp8:
                self.out_features = int(qw.shape[0])
                self.in_features = int(qw.shape[1])
                self.weight = None
                self.qweight = qw
                self.weight_scale = ws.to(device=dev, dtype=torch.float32)
                self.weight_scale_2 = None
                self.scale_unswizzled = True
                self.quant_format = "fp8"
                return

            ws2 = handle.get_tensor(ws2_key).to(device=dev, dtype=torch.float32)
            self.out_features = int(qw.shape[0])
            self.in_features = int(qw.shape[1]) * 2
            self.weight = None
            self.qweight = qw
            self.weight_scale_2 = ws2
            self.quant_format = "nvfp4"

            allow_w4a4 = native and not (self.full_precision_matrix_mult and not _env_flag("H3_CONDITIONER_NATIVE_NVFP4"))
            if allow_w4a4:
                self.weight_scale = ws
                self.scale_unswizzled = False
            else:
                self.weight_scale = from_blocked_u8(ws, self.out_features, self.in_features // 16)
                self.scale_unswizzled = True
            return

        w = handle.get_tensor(f"{prefix}.weight")
        w_dtype = torch.float32 if fp32 else compute_dtype
        self.out_features = int(w.shape[0])
        self.in_features = int(w.shape[1])
        self.qweight = None
        self.weight_scale = None
        self.weight_scale_2 = None
        self.weight = w.to(device=dev, dtype=w_dtype)
        self.quant_format = "dense"

    def load(
        self,
        handle: Any,
        prefix: str,
        target_device: torch.device | str,
        profile: Any,
        *,
        bias_dtype: torch.dtype | None = None,
        upcast_fp32: bool | None = None,
        available_keys: set[str] | frozenset[str] | None = None,
    ) -> None:
        """Load using settings from a `HardwareProfile`."""
        self.load_from_safe_open(
            handle,
            prefix,
            target_device,
            profile.compute_dtype,
            use_native_nvfp4=profile.use_native_nvfp4,
            bias_dtype=bias_dtype,
            upcast_fp32=upcast_fp32,
            available_keys=available_keys,
        )

    def _native_nvfp4_linear(self, hidden_states: torch.Tensor) -> torch.Tensor:
        import comfy_kitchen as ck

        x_2d = hidden_states.reshape(-1, self.in_features)
        orig_m = x_2d.shape[0]
        needs_pad = (orig_m % 16 != 0) or (self.in_features % 16 != 0)
        act_scale = (torch.amax(x_2d.abs()) / (448.0 * 6.0)).to(torch.float32)
        act_scale = torch.clamp(act_scale, min=1e-12)
        qx, block_scale_a = ck.quantize_nvfp4(x_2d, act_scale, pad_16x=needs_pad)
        out_2d = ck.scaled_mm_nvfp4(
            qx,
            self.qweight,
            tensor_scale_a=act_scale,
            tensor_scale_b=self.weight_scale_2,
            block_scale_a=block_scale_a,
            block_scale_b=self.weight_scale,
            bias=None,
            out_dtype=hidden_states.dtype,
        )
        if out_2d.shape[0] != orig_m or out_2d.shape[1] != self.out_features:
            out_2d = out_2d[:orig_m, : self.out_features]
        out = out_2d.reshape(*hidden_states.shape[:-1], self.out_features)
        if self.bias is not None:
            out = out + self.bias.to(dtype=out.dtype)
        return out

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.pre_quant_scale is not None:
            scale = self.pre_quant_scale
            if scale.device != hidden_states.device or scale.dtype != hidden_states.dtype:
                scale = scale.to(device=hidden_states.device, dtype=hidden_states.dtype)
            hidden_states = hidden_states * scale

        if hidden_states.numel() == 0:
            out_dtype = torch.float32 if self.upcast_fp32 else (self.weight.dtype if self.weight is not None else hidden_states.dtype)
            out = hidden_states.new_empty((*hidden_states.shape[:-1], self.out_features), dtype=out_dtype)
            if self.bias is not None:
                out = out + self.bias.to(device=out.device, dtype=out.dtype)
            return out

        if self.qweight is not None:
            if self.quant_format == "fp8":
                scale = self.weight_scale.to(device=self.qweight.device, dtype=hidden_states.dtype)
                w = self.qweight.to(dtype=hidden_states.dtype) * scale
                b = self.bias.to(dtype=hidden_states.dtype) if self.bias is not None else None
                out = F.linear(hidden_states, w, b)
                del w
            else:
                allow_w4a4 = (
                    self.use_native_nvfp4
                    and hidden_states.is_cuda
                    and not (self.full_precision_matrix_mult and not _env_flag("H3_CONDITIONER_NATIVE_NVFP4"))
                )
                if allow_w4a4:
                    try:
                        out = self._native_nvfp4_linear(hidden_states)
                    except (RuntimeError, TypeError):
                        w = dequantize_nvfp4_linear_weight(
                            self.qweight,
                            self.weight_scale,
                            self.weight_scale_2,
                            self.out_features,
                            self.in_features,
                            hidden_states.dtype,
                            unswizzled=self.scale_unswizzled,
                        )
                        b = self.bias.to(dtype=hidden_states.dtype) if self.bias is not None else None
                        out = F.linear(hidden_states, w, b)
                        del w
                else:
                    w = dequantize_nvfp4_linear_weight(
                        self.qweight,
                        self.weight_scale,
                        self.weight_scale_2,
                        self.out_features,
                        self.in_features,
                        hidden_states.dtype,
                        unswizzled=self.scale_unswizzled,
                    )
                    b = self.bias.to(dtype=hidden_states.dtype) if self.bias is not None else None
                    out = F.linear(hidden_states, w, b)
                    del w
        elif self.weight is not None:
            x = hidden_states if hidden_states.dtype == self.weight.dtype else hidden_states.to(self.weight.dtype)
            b = self.bias if (self.bias is None or self.bias.dtype == self.weight.dtype) else self.bias.to(self.weight.dtype)
            out = F.linear(x, self.weight, b)
        else:
            raise RuntimeError("H3Linear has neither quantized nor dense weights loaded")

        if self._lora_branches:
            grad = torch.is_grad_enabled()
            for lora_a, lora_b, scale, out_slice in self._lora_branches:
                x_in = hidden_states if hidden_states.dtype == lora_a.dtype else hidden_states.to(dtype=lora_a.dtype)
                delta = F.linear(F.linear(x_in, lora_a), lora_b)
                if scale != 1.0:
                    delta = delta * scale
                if delta.dtype != out.dtype:
                    delta = delta.to(dtype=out.dtype)
                if out_slice is None:
                    out = out + delta if grad else out.add_(delta)
                else:
                    start, end = out_slice
                    if grad:
                        out = out.clone()
                        out[..., start:end] = out[..., start:end] + delta
                    else:
                        out[..., start:end].add_(delta)
        return out


class H3RMSNorm(nn.Module):
    """RMSNorm module loading weights straight from `safe_open`."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.register_buffer("weight", None, persistent=True)

    def load_from_safe_open(
        self,
        handle: Any,
        key: str,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        self.weight = handle.get_tensor(key).to(device=torch.device(device), dtype=dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return _rms_norm(hidden_states, self.weight, self.eps)


class H3AdaLN(nn.Module):
    """FP32 bottleneck AdaLN projection with optional LoRA grid branches."""

    def __init__(
        self,
        out_features: int,
        in_features: int = 8,
        hidden_size: int = 5376,
        lora_in_features: int = 2688,
    ) -> None:
        super().__init__()
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.hidden_size = int(hidden_size)
        self.lora_in_features = int(lora_in_features)
        self.num_chunks = 6 if out_features == 6 * 3 * hidden_size else max(1, out_features // hidden_size)
        self.linear = H3Linear(in_features, out_features, bias=True, upcast_fp32=True)
        self._lora_branches: list[tuple[torch.Tensor, torch.Tensor, float]] = []

    @property
    def logical_shape(self) -> tuple[int, int]:
        return (self.out_features, self.lora_in_features)

    def clear_loras(self) -> None:
        self._lora_branches.clear()

    def add_lora_branch(self, a: torch.Tensor, b: torch.Tensor, scale: float) -> None:
        self._lora_branches.append((a, b, float(scale)))

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> H3AdaLN:
        cur_dev = self.linear.target_device
        probe_dev = fn(torch.empty((), dtype=torch.float32, device=cur_dev)).device
        super()._apply(fn)
        if self._lora_branches:
            self._lora_branches = [
                (a.to(device=probe_dev, dtype=torch.float32), b.to(device=probe_dev, dtype=torch.float32), scale)
                for a, b, scale in self._lora_branches
            ]
        return self

    def _resolve_prefix(self, handle: Any, prefix: str, available_keys: set[str] | frozenset[str] | None) -> str:
        keys = _safe_open_keys(handle, available_keys)
        if f"{prefix}.weight" in keys:
            return prefix
        if f"{prefix}.linear.weight" in keys:
            return f"{prefix}.linear"
        raise KeyError(f"AdaLN weights not found for prefix {prefix!r}")

    def load_from_safe_open(
        self,
        handle: Any,
        prefix: str,
        device: torch.device | str,
        *,
        available_keys: set[str] | frozenset[str] | None = None,
    ) -> None:
        resolved = self._resolve_prefix(handle, prefix, available_keys)
        self.linear.load_from_safe_open(
            handle,
            resolved,
            device,
            torch.float32,
            use_native_nvfp4=False,
            bias_dtype=torch.float32,
            upcast_fp32=True,
            available_keys=available_keys,
        )

    def load(
        self,
        handle: Any,
        prefix: str,
        target_device: torch.device | str,
        available_keys: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.load_from_safe_open(handle, prefix, target_device, available_keys=available_keys)

    def forward(
        self,
        time_embedding: torch.Tensor,
        output_dtype: torch.dtype | None = None,
        lora_time_embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        mod = self.linear(time_embedding.to(torch.float32))
        if self._lora_branches and lora_time_embedding is not None:
            for lora_a, lora_b, scale in self._lora_branches:
                x_in = lora_time_embedding if lora_time_embedding.dtype == lora_a.dtype else lora_time_embedding.to(lora_a.dtype)
                delta = F.linear(F.linear(x_in, lora_a), lora_b).to(torch.float32)
                mod = mod + (delta * scale if scale != 1.0 else delta)
        chunks = mod.reshape(-1, self.num_chunks * self.hidden_size).chunk(self.num_chunks, dim=-1)
        if output_dtype is not None:
            return tuple(chunk.to(dtype=output_dtype) for chunk in chunks)
        return tuple(chunks)
