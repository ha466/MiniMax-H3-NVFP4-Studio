"""Verification tests for portable NVFP4 dequantization, RoPE/RMSNorm, H3Linear/H3AdaLN, and gating."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import h3_nvfp4_ops as ops
from h3_runtime import select_attention_backend, select_compute_dtype

_E2M1_POSITIVE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _reference_quantize_nvfp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference TensorCoreNVFP4Layout quantization (`hi_first=True`, cuBLAS `to_blocked` 128x4 scales)."""
    rows, cols = weight.shape
    assert cols % 16 == 0
    w_f32 = weight.float()
    scale2 = (torch.amax(w_f32.abs()) / (448.0 * 6.0)).clamp(min=1e-12).reshape(())

    blocks = w_f32.reshape(rows, cols // 16, 16)
    block_scales = blocks.abs().amax(dim=-1) / 6.0
    scaled_block_scales = (block_scales / scale2).clamp(max=448.0).to(torch.float8_e4m3fn)
    total_scale = scale2 * scaled_block_scales.to(torch.float32)

    safe_scale = torch.where(total_scale == 0, torch.ones_like(total_scale), total_scale)
    scaled = torch.where(total_scale.unsqueeze(-1) == 0, 0.0, blocks / safe_scale.unsqueeze(-1))
    scaled = scaled.clamp(-6.0, 6.0).reshape(rows, cols)

    signs = (scaled < 0).to(torch.uint8) << 3
    mags = scaled.abs().unsqueeze(-1)
    idx = (mags - _E2M1_POSITIVE.view(1, 1, -1)).abs().argmin(dim=-1).to(torch.uint8)
    nibbles = signs | idx
    qweight = ((nibbles[:, 0::2] << 4) | nibbles[:, 1::2]).contiguous()
    blocked_scales = ops.to_blocked_u8(scaled_block_scales.view(torch.uint8), flatten=False).view(torch.float8_e4m3fn)
    return qweight, blocked_scales, scale2


def _reference_ck_dequant_f32(
    qweight: torch.Tensor,
    blocked_scales: torch.Tensor,
    scale2: torch.Tensor,
    out_features: int,
    in_features: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Reference `ck_comfy_kitchen` dequantization in FP32-accumulate -> target `dtype`."""
    lut = torch.tensor(ops._E2M1_VALUES, dtype=torch.float32, device=qweight.device)
    hi = (qweight >> 4).long()
    lo = (qweight & 0x0F).long()
    unpacked = torch.stack((hi, lo), dim=-1).reshape(out_features, in_features // 16, 16)
    unblocked = ops.from_blocked_u8(blocked_scales, out_features, in_features // 16).view(torch.float8_e4m3fn)
    total_scale = unblocked.to(torch.float32) * scale2.to(torch.float32)
    return (lut[unpacked] * total_scale.unsqueeze(-1)).reshape(out_features, in_features).to(dtype)


def _reference_diffusers_rope(
    hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Exact copy of `diffusers.models.transformers.transformer_minimax_h3._apply_rotary_emb`."""
    rotary_dim = cos.shape[-1]
    x_rot = hidden_states[..., :rotary_dim]
    x_pass = hidden_states[..., rotary_dim:]
    c = cos.to(hidden_states.dtype)[None, :, None, :]
    s = sin.to(hidden_states.dtype)[None, :, None, :]
    x1, x2 = x_rot.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    x_rot = x_rot * c + rotated * s
    return torch.cat((x_rot, x_pass), dim=-1).contiguous()


@pytest.mark.parametrize("shape", [(64, 64), (130, 160), (257, 96)])
def test_to_blocked_and_from_blocked_u8_roundtrip(shape):
    raw = torch.randint(0, 256, shape, dtype=torch.uint8)
    blocked = ops.to_blocked_u8(raw, flatten=False)
    assert blocked.shape == (((shape[0] + 127) // 128) * 128, ((shape[1] + 3) // 4) * 4)
    restored = ops.from_blocked_u8(blocked, shape[0], shape[1])
    assert torch.equal(restored, raw)


def test_fp8_e4m3fn_bitwise_decoder_matches_torch_across_all_256_codes():
    u8 = torch.arange(256, dtype=torch.uint8)
    ref = u8.view(torch.float8_e4m3fn).to(torch.float32)

    # Exercise the pure-bitwise fallback path explicitly.
    s_u32 = u8.to(torch.int32)
    s_sign = (s_u32 & 0x80) << 24
    s_exp = (s_u32 >> 3) & 0xF
    s_man = s_u32 & 0x7
    normal = (s_sign | ((s_exp + 120) << 23) | (s_man << 20)).view(torch.float32)
    sub = s_man.to(torch.float32) * (1.0 / 512.0)
    sub = torch.where((s_u32 & 0x80) != 0, -sub, sub)
    res = torch.where(s_exp == 0, sub, normal)
    res = torch.where((s_exp == 15) & (s_man == 7), torch.full_like(res, float("nan")), res)

    nan_mask = torch.isnan(ref)
    assert torch.equal(nan_mask, torch.isnan(res))
    assert torch.equal(res[~nan_mask], ref[~nan_mask])
    assert torch.equal(torch.signbit(res[~nan_mask]), torch.signbit(ref[~nan_mask]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(128, 128), (130, 160), (4112, 32)])
def test_nvfp4_dequant_matches_reference_bit_for_bit(dtype, shape):
    torch.manual_seed(0)
    rows, cols = shape
    w = (torch.randn(rows, cols) * 1.5).to(dtype)
    w[0, :16] = 0.0  # Ensure zero block scale edge case is covered.
    qweight, blocked_scales, scale2 = _reference_quantize_nvfp4(w)

    ref = _reference_ck_dequant_f32(qweight, blocked_scales, scale2, rows, cols, dtype)
    unswizzled = ops.from_blocked_u8(blocked_scales, rows, cols // 16)

    got_unswizzled = ops.dequantize_nvfp4_linear_weight(
        qweight, unswizzled, scale2, rows, cols, dtype, unswizzled=True
    )
    got_swizzled = ops.dequantize_nvfp4_linear_weight(
        qweight, blocked_scales, scale2, rows, cols, dtype, unswizzled=False
    )
    assert torch.equal(got_unswizzled, ref)
    assert torch.equal(got_swizzled, ref)

    if torch.cuda.is_available():
        q_gpu = qweight.cuda()
        u_gpu = unswizzled.cuda()
        s2_gpu = scale2.cuda()
        got_gpu = ops.dequantize_nvfp4_linear_weight(
            q_gpu, u_gpu, s2_gpu, rows, cols, dtype, unswizzled=True, use_triton=True
        )
        assert torch.equal(got_gpu.cpu(), ref)


@pytest.mark.parametrize("dtype,atol", [(torch.float16, 1e-3), (torch.bfloat16, 1e-2)])
@pytest.mark.parametrize("rot_dim", [96, 128])
def test_portable_rms_rope_split_half_matches_diffusers_numerically(dtype, atol, rot_dim):
    torch.manual_seed(7)
    seq_len, heads, head_dim = 11, 4, 128
    q = torch.randn(1, seq_len, heads, head_dim, dtype=dtype)
    k = torch.randn(1, seq_len, heads, head_dim, dtype=dtype)
    qw = (0.5 + torch.rand(head_dim, dtype=dtype)).contiguous()
    kw = (0.5 + torch.rand(head_dim, dtype=dtype)).contiguous()

    half_rot = rot_dim // 2
    angles = torch.randn(seq_len, half_rot, dtype=torch.float32)
    cos_full = torch.cat((angles.cos(), angles.cos()), dim=-1)
    sin_full = torch.cat((angles.sin(), angles.sin()), dim=-1)

    q_ref = _reference_diffusers_rope(F.rms_norm(q, (head_dim,), weight=qw, eps=1e-5), cos_full, sin_full)
    k_ref = _reference_diffusers_rope(F.rms_norm(k, (head_dim,), weight=kw, eps=1e-5), cos_full, sin_full)

    # Test tuple `(cos, sin)` no-grad in-place path.
    q1, k1 = q.clone(), k.clone()
    with torch.no_grad():
        q_out, k_out = ops.portable_rms_rope_split_half_(
            q1, k1, (cos_full[:, :half_rot], sin_full[:, :half_rot]), q_weight=qw, k_weight=kw, epsilon=1e-5, rot_dim=rot_dim
        )
    assert q_out is q1 and k_out is k1
    assert torch.allclose(q1, q_ref, atol=atol, rtol=atol)
    assert torch.allclose(k1, k_ref, atol=atol, rtol=atol)

    # Test `freqs_cis` 2x2 table positional calling convention + grad-enabled out-of-place mode.
    c = angles.cos().to(dtype)[None, :, None, :]
    s = angles.sin().to(dtype)[None, :, None, :]
    freqs_cis = torch.empty((*c.shape, 2, 2), dtype=dtype)
    freqs_cis[..., 0, 0] = c
    freqs_cis[..., 0, 1] = -s
    freqs_cis[..., 1, 0] = s
    freqs_cis[..., 1, 1] = c

    q2 = q.clone().requires_grad_(True)
    k2 = k.clone().requires_grad_(True)
    q_grad, k_grad = ops.portable_rms_rope_split_half_(q2, k2, freqs_cis, qw, kw, 1e-5, rot_dim)
    assert torch.allclose(q_grad, q_ref, atol=atol, rtol=atol)
    assert torch.allclose(k_grad, k_ref, atol=atol, rtol=atol)
    (q_grad.sum() + k_grad.sum()).backward()
    assert q2.grad is not None and k2.grad is not None


def test_capability_gating_strictly_gates_blackwell_w4a4():
    # Blackwell SM 12.0 + CUDA 13 + comfy_kitchen active -> True.
    assert ops.has_blackwell_w4a4(
        cuda_available=True,
        device_capability_fn=lambda _: (12, 0),
        cuda_version="13.0",
        ck_probe_fn=lambda: True,
    )
    # Blackwell SM 12.0 on CUDA 12.x -> MUST fall back to False.
    assert not ops.has_blackwell_w4a4(
        cuda_available=True,
        device_capability_fn=lambda _: (12, 0),
        cuda_version="12.8",
        ck_probe_fn=lambda: True,
    )
    # T4 (7, 5), A100 (8, 0), L4 (8, 9) -> always False even with CUDA 13.
    for sm in ((7, 5), (8, 0), (8, 9)):
        assert not ops.has_blackwell_w4a4(
            cuda_available=True,
            device_capability_fn=lambda _, cap=sm: cap,
            cuda_version="13.0",
            ck_probe_fn=lambda: True,
        )
    # CUDA absent or comfy_kitchen missing -> False.
    assert not ops.has_blackwell_w4a4(
        cuda_available=False,
        device_capability_fn=lambda _: (12, 0),
        cuda_version="13.0",
        ck_probe_fn=lambda: True,
    )
    assert not ops.has_blackwell_w4a4(
        cuda_available=True,
        device_capability_fn=lambda _: (12, 0),
        cuda_version="13.0",
        ck_probe_fn=lambda: False,
    )
    assert select_compute_dtype((7, 5)) == torch.float16
    assert select_attention_backend((7, 5)) == "_native_efficient"
    assert select_compute_dtype((8, 9)) == torch.bfloat16
    assert select_attention_backend((8, 9)) == "_native_cudnn"


class _FakeHandle:
    def __init__(self, tensors: dict[str, torch.Tensor]):
        self._tensors = tensors

    def keys(self):
        return list(self._tensors.keys())

    def get_tensor(self, key: str) -> torch.Tensor:
        return self._tensors[key]


def test_h3_linear_awq_pre_quant_scale_and_fp32_to_protection():
    torch.manual_seed(42)
    in_f, out_f = 32, 16
    w = torch.randn(out_f, in_f, dtype=torch.bfloat16)
    qw, blocked, s2 = _reference_quantize_nvfp4(w)
    pre_scale = torch.linspace(0.5, 1.5, in_f, dtype=torch.bfloat16)
    cq = torch.tensor(list(json.dumps({"format": "nvfp4", "full_precision_matrix_mult": True}).encode("utf-8")), dtype=torch.uint8)

    handle = _FakeHandle({
        "proj.weight": qw,
        "proj.weight_scale": blocked,
        "proj.weight_scale_2": s2,
        "proj.comfy_quant": cq,
        "proj.pre_quant_scale": pre_scale,
    })

    # Even when use_native_nvfp4=True, full_precision_matrix_mult=True keeps scale unswizzled and disables W4A4 by default.
    lin = ops.H3Linear(in_f, out_f, bias=False, use_native_nvfp4=True)
    lin.load_from_safe_open(handle, "proj", "cpu", torch.float16)
    assert lin.full_precision_matrix_mult is True
    assert lin.scale_unswizzled is True
    assert lin.weight_scale.dtype == torch.uint8

    x = torch.randn(2, 5, in_f, dtype=torch.float16)
    w_ref = ops.dequantize_nvfp4_linear_weight(qw, blocked, s2, out_f, in_f, torch.float16, unswizzled=False)
    expected = F.linear(x * pre_scale.to(torch.float16), w_ref)
    assert torch.allclose(lin(x), expected, atol=1e-3, rtol=1e-3)

    # Casting to bfloat16 must NOT downcast weight_scale_2 (F32) or weight_scale (U8).
    lin.to(torch.bfloat16)
    assert lin.weight_scale_2.dtype == torch.float32
    assert lin.weight_scale.dtype == torch.uint8
    assert lin.pre_quant_scale.dtype == torch.bfloat16


def test_h3_linear_upcast_fp32_and_adaln_preserve_precision_across_casts():
    w_f16 = torch.randn(12, 8, dtype=torch.float16)
    b_f16 = torch.randn(12, dtype=torch.float16)
    handle = _FakeHandle({"adaln.linear.weight": w_f16, "adaln.linear.bias": b_f16})

    adaln = ops.H3AdaLN(out_features=12, in_features=8, hidden_size=4)
    adaln.load(handle, "adaln", "cpu")
    assert adaln.linear.weight.dtype == torch.float32
    assert adaln.linear.bias.dtype == torch.float32

    a = torch.randn(2, 16, dtype=torch.float32)
    b = torch.randn(12, 2, dtype=torch.float32)
    adaln.add_lora_branch(a, b, 0.5)

    # Attempting to downcast with .to(torch.float16) must keep FP32 weights and LoRA branches intact.
    adaln.to(torch.float16)
    assert adaln.linear.weight.dtype == torch.float32
    assert adaln.linear.bias.dtype == torch.float32
    assert adaln._lora_branches[0][0].dtype == torch.float32

    # Empty input must keep float32 output on upcast_fp32=True linears.
    empty_out = adaln.linear(torch.empty((1, 0, 8), dtype=torch.float16))
    assert empty_out.dtype == torch.float32 and empty_out.shape == (1, 0, 12)

    t_emb = torch.randn(3, 8, dtype=torch.float32)
    lora_emb = torch.randn(3, 16, dtype=torch.float16)
    chunks = adaln(t_emb, output_dtype=torch.float16, lora_time_embedding=lora_emb)
    assert len(chunks) == 3 and all(c.shape == (3, 4) and c.dtype == torch.float16 for c in chunks)
    ref_mod = F.linear(t_emb, w_f16.float(), b_f16.float()) + 0.5 * F.linear(F.linear(lora_emb.float(), a), b)
    assert torch.allclose(torch.cat(chunks, dim=-1), ref_mod.to(torch.float16), atol=1e-3, rtol=1e-3)
