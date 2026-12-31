"""Unit tests for VRAM-based Q4/NVFP4 vs Q8/FP8 auto-selection and Kaggle 2xT4 decode OOM fixes."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import h3_nvfp4 as nvfp4_mod
from h3_nvfp4_ops import H3Linear
import h3_runtime as rt
from h3_vae_loader import _should_stream_decode_to_cpu


class _FakeHandle:
    def __init__(self, tensors: dict[str, torch.Tensor]):
        self._tensors = tensors

    def keys(self):
        return self._tensors.keys()

    def get_tensor(self, key: str) -> torch.Tensor:
        return self._tensors[key]

    def get_slice(self, key: str):
        t = self._tensors[key]
        return types.SimpleNamespace(get_shape=lambda: list(t.shape))


def _props(major: int, minor: int, vram_gib: float):
    return {"major": major, "minor": minor, "total_memory": int(vram_gib * (1024**3))}


@pytest.mark.parametrize(
    "count,major,minor,vram,expected_profile,expected_quant",
    [
        (1, 12, 0, 95.0, "colab_g4", "fp8"),
        (1, 8, 0, 79.2, "colab_a100_80", "fp8"),
        (1, 8, 0, 39.6, "colab_a100_40", "nvfp4"),
        (1, 8, 9, 22.5, "colab_l4", "nvfp4"),
        (2, 7, 5, 14.56, "kaggle_t4x2", "nvfp4"),
    ],
)
def test_auto_selects_q8_fp8_or_q4_nvfp4_by_vram(
    monkeypatch, count, major, minor, vram, expected_profile, expected_quant
):
    monkeypatch.delenv("H3_QUANT", raising=False)
    monkeypatch.delenv("H3_FP8_MIN_VRAM_GIB", raising=False)
    profile = rt.detect_hardware_profile(
        "auto",
        cuda_available=True,
        device_count=count,
        device_props_fn=lambda _i: _props(major, minor, vram),
        cuda_version="13.0",
        ram_gib=128.0,
        native_nvfp4_probe=lambda _sm, _maj: False,
    )
    assert profile.name == expected_profile
    assert profile.dit_quant == expected_quant
    repo, fname, quant = rt.resolve_dit_source(profile, "basic")
    ref_repo, ref_fname, ref_quant = rt.resolve_dit_source(profile, "reference")
    assert quant == ref_quant == expected_quant
    if expected_quant == "fp8":
        assert repo == ref_repo == "Comfy-Org/MiniMax-H3"
        assert fname.endswith("minimax_h3_fl2va_pruned_fp8_scaled.safetensors")
        assert ref_fname.endswith("minimax_h3_ref2va_pruned_fp8_scaled.safetensors")
        assert "Q8/fp8-scaled" in rt.format_profile_summary(profile)
    else:
        assert repo == ref_repo == "lilcheaty/MiniMax-H3-NVFP4"
        assert fname == "minimax_h3_fl2va_pruned_nvfp4.safetensors"
        assert ref_fname == "minimax_h3_ref2va_pruned_nvfp4.safetensors"
        assert "Q4/" in rt.format_profile_summary(profile)


def test_quant_env_overrides_and_validation(monkeypatch):
    monkeypatch.setenv("H3_QUANT", "q4")
    assert rt.resolve_dit_quant(95.0) == "nvfp4"
    monkeypatch.setenv("H3_QUANT", "q8")
    assert rt.resolve_dit_quant(16.0) == "fp8"
    monkeypatch.setenv("H3_QUANT", "auto")
    monkeypatch.setenv("H3_FP8_MIN_VRAM_GIB", "90")
    assert rt.resolve_dit_quant(80.0) == "nvfp4"
    assert rt.resolve_dit_quant(94.0) == "fp8"
    monkeypatch.setenv("H3_QUANT", "invalid_q")
    with pytest.raises(ValueError, match="H3_QUANT"):
        rt.resolve_dit_quant(95.0)


def test_h3_linear_fp8_load_forward_lora_and_rejects_convrot():
    torch.manual_seed(0)
    dense = torch.randn(32, 64, dtype=torch.float32) * 0.5
    scale = (dense.abs().max() / 448.0).clamp(min=1e-6)
    fp8_w = (dense / scale).to(torch.float8_e4m3fn)
    cq = torch.tensor(list(json.dumps({"format": "float8_e4m3fn", "full_precision_matrix_mult": True}).encode("utf-8")), dtype=torch.uint8)
    handle = _FakeHandle(
        {
            "proj.weight": fp8_w,
            "proj.weight_scale": scale,
            "proj.input_scale": torch.tensor(1.0, dtype=torch.float32),
            "proj.comfy_quant": cq,
        }
    )

    layer = H3Linear(64, 32, bias=False)
    layer.load_from_safe_open(handle, "proj", "cpu", torch.float32)
    assert layer.quant_format == "fp8"
    assert layer.qweight.dtype == torch.float8_e4m3fn
    assert (layer.out_features, layer.in_features) == (32, 64)

    x = torch.randn(2, 5, 64, dtype=torch.float32)
    out = layer(x)
    ref = F.linear(x, fp8_w.to(torch.float32) * scale)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    # Activation-space LoRA branches must work cleanly on FP8 layers too.
    lora_a = torch.randn(4, 64, dtype=torch.float32) * 0.05
    lora_b = torch.randn(32, 4, dtype=torch.float32) * 0.05
    layer.add_lora_branch(lora_a, lora_b, 0.5, None)
    out_lora = layer(x)
    assert torch.allclose(out_lora, ref + 0.5 * F.linear(F.linear(x, lora_a), lora_b), atol=1e-5, rtol=1e-5)

    # Unsupported ConvRot INT8 must fail fast with a clear ValueError.
    int8_cq = torch.tensor(
        list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode("utf-8")),
        dtype=torch.uint8,
    )
    bad_handle = _FakeHandle(
        {
            "proj.weight": torch.zeros(32, 64, dtype=torch.int8),
            "proj.weight_scale": torch.ones(32, 1, dtype=torch.float32),
            "proj.comfy_quant": int8_cq,
        }
    )
    with pytest.raises(ValueError, match="ConvRot"):
        H3Linear(64, 32).load_from_safe_open(bad_handle, "proj", "cpu", torch.float32)


def test_infer_checkpoint_spec_distinguishes_fp8_and_nvfp4():
    base = {
        "blocks.0.norm1.weight": torch.zeros(256),
        "token_refiner.blocks.0.norm1.weight": torch.zeros(256),
        "condition_proj.weight": torch.zeros(256, 128),
        "video_patch_proj.weight": torch.zeros(256, 96),
        "audio_patch_proj.weight": torch.zeros(256, 32),
        "blocks.0.attn.q_norm.weight": torch.zeros(64),
        "rope.inv_freq": torch.zeros(16),
        "adaln_t_table": torch.zeros(1025, 8),
    }
    fp8_spec = nvfp4_mod._infer_checkpoint_spec(
        _FakeHandle({
            **base,
            "blocks.0.attn.out_proj.weight": torch.zeros(256, 256, dtype=torch.float8_e4m3fn),
            "blocks.0.attn.out_proj.weight_scale": torch.tensor(1.0),
            "blocks.0.mlp.fc2.weight": torch.zeros(256, 512, dtype=torch.float8_e4m3fn),
            "blocks.0.mlp.fc2.weight_scale": torch.tensor(1.0),
        }),
        set(base) | {
            "blocks.0.attn.out_proj.weight", "blocks.0.attn.out_proj.weight_scale",
            "blocks.0.mlp.fc2.weight", "blocks.0.mlp.fc2.weight_scale",
        },
    )
    assert fp8_spec["num_attention_heads"] == 4
    assert fp8_spec["ffn_dim"] == 512

    fp4_spec = nvfp4_mod._infer_checkpoint_spec(
        _FakeHandle({
            **base,
            "blocks.0.attn.out_proj.weight": torch.zeros(256, 128, dtype=torch.uint8),
            "blocks.0.attn.out_proj.weight_scale": torch.zeros(256, 16, dtype=torch.uint8),
            "blocks.0.attn.out_proj.weight_scale_2": torch.tensor(1.0),
            "blocks.0.mlp.fc2.weight": torch.zeros(256, 256, dtype=torch.uint8),
            "blocks.0.mlp.fc2.weight_scale": torch.zeros(256, 32, dtype=torch.uint8),
            "blocks.0.mlp.fc2.weight_scale_2": torch.tensor(1.0),
        }),
        set(base) | {
            "blocks.0.attn.out_proj.weight", "blocks.0.attn.out_proj.weight_scale", "blocks.0.attn.out_proj.weight_scale_2",
            "blocks.0.mlp.fc2.weight", "blocks.0.mlp.fc2.weight_scale", "blocks.0.mlp.fc2.weight_scale_2",
        },
    )
    assert fp4_spec["num_attention_heads"] == 4
    assert fp4_spec["ffn_dim"] == 512


def test_should_stream_decode_to_cpu_uses_per_gpu_vram(monkeypatch):
    monkeypatch.delenv("H3_VAE_CPU_STREAM", raising=False)
    t4x2 = rt.detect_hardware_profile(
        "auto",
        cuda_available=True,
        device_count=2,
        device_props_fn=lambda _i: _props(7, 5, 14.56),
        cuda_version="12.4",
        ram_gib=29.0,
        native_nvfp4_probe=lambda _sm, _maj: False,
    )
    a100_40 = rt.detect_hardware_profile(
        "auto",
        cuda_available=True,
        device_count=1,
        device_props_fn=lambda _i: _props(8, 0, 39.6),
        cuda_version="12.4",
        ram_gib=83.0,
        native_nvfp4_probe=lambda _sm, _maj: False,
    )
    assert _should_stream_decode_to_cpu(torch.device("cuda:0"), t4x2, None) is True
    assert _should_stream_decode_to_cpu(torch.device("cuda:0"), a100_40, None) is False


def test_decode_outputs_parks_unused_modules_on_low_vram(monkeypatch):
    events: list[str] = []

    class _Sub(nn.Module):
        def __init__(self, tag: str):
            super().__init__()
            self.tag = tag
            self.device = torch.device("cpu")

        def to(self, device):
            events.append(f"{self.tag}->{device}")
            self.device = torch.device(device)
            return self

    class _FakeVideoVae:
        def __init__(self):
            self.encoder = _Sub("encoder")
            self.quant_conv = _Sub("quant_conv")
            self.device = torch.device("cpu")

        def to(self, device):
            events.append(f"video_vae->{device}")
            self.device = torch.device(device)
            return self

    class _FakeAudioVae:
        def __init__(self):
            self.config = types.SimpleNamespace(latents_mean=[0.0], latents_std=[1.0], sampling_rate=32000)
            self.device = torch.device("cpu")

        def to(self, device):
            events.append(f"audio_vae->{device}")
            self.device = torch.device(device)
            return self

        def decode(self, x, return_dict=False):
            events.append("audio_decode")
            return (torch.zeros(1, 2, 100),)

    v_vae = _FakeVideoVae()
    a_vae = _FakeAudioVae()
    # Extract `_decode_outputs` directly from h3_split_blocks.py so the test needs no `diffusers` install.
    split_path = Path(__file__).resolve().parents[1] / "h3_split_blocks.py"
    tree = ast.parse(split_path.read_text(encoding="utf-8"), filename=str(split_path))
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "H3NVFP4Pipeline")
    method_node = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "_decode_outputs")
    class _FakeAudioLatents:
        device = torch.device("cpu")

        def to(self, device=None, dtype=None):
            return torch.zeros(1, 1, 1, dtype=dtype or torch.float32)

    from contextlib import nullcontext

    fake_torch = types.SimpleNamespace(
        float32=torch.float32,
        cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
        as_tensor=lambda val, device=None, dtype=None: torch.as_tensor(val, dtype=dtype),
        autocast=lambda **kw: nullcontext(),
        no_grad=lambda: nullcontext(),
    )
    ns = {
        "torch": fake_torch,
        "_module_device": lambda _m, fallback=None: torch.device("cuda:0"),
    }
    exec(compile(ast.Module(body=[method_node], type_ignores=[]), str(split_path), "exec"), ns)
    monkeypatch.setattr(
        "h3_vae_loader.decode_video_latents",
        lambda *a, **k: (events.append("video_decode") or torch.zeros(1, 3, 2, 8, 8)),
    )

    t4x2_profile = rt.detect_hardware_profile(
        "auto",
        cuda_available=True,
        device_count=2,
        device_props_fn=lambda _i: _props(7, 5, 14.56),
        cuda_version="12.4",
        ram_gib=29.0,
        native_nvfp4_probe=lambda _sm, _maj: False,
    )
    mgr = types.SimpleNamespace(
        profile=t4x2_profile,
        acquire_vaes_for_decode=lambda: (v_vae, a_vae),
        release_vaes=lambda: events.append("release_vaes"),
    )
    fake_self = types.SimpleNamespace(manager=mgr)
    ns["_decode_outputs"](fake_self, torch.zeros(1, 1, 1, 1, 1), _FakeAudioLatents(), types.SimpleNamespace(), "pt")

    assert events.index("audio_vae->cpu") < events.index("video_decode")
    assert events.index("encoder->cpu") < events.index("video_decode")
    assert events.index("quant_conv->cpu") < events.index("video_decode")
    assert events.index("video_decode") < events.index("video_vae->cpu") < events.index("audio_vae->cuda:0") < events.index("audio_decode")
    assert events[-1] == "release_vaes"

    # Also confirm `run()` clears local `dit`, `denoise_pipe`, and `d_state` references before `release_dit()`.
    run_node = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    run_src = ast.get_source_segment(split_path.read_text(encoding="utf-8"), run_node) or ""
    assert "d_state = None" in run_src
    assert "denoise_pipe = None" in run_src
    assert "dit = None" in run_src
    assert run_src.index("dit = None") < run_src.index("self.manager.release_dit()")


def test_decode_video_runs_under_no_grad_and_logs_stderr_levels():
    from h3_vae_loader import decode_video_with_device_safety
    import h3_agent_api as api

    seen_grad = []

    class _GradProbeVae:
        config = types.SimpleNamespace(latents_mean=[0.0], latents_std=[1.0])

        def decode(self, z, return_dict=False):
            seen_grad.append(torch.is_grad_enabled())
            return (torch.zeros(1, 3, 1, 2, 2),)

    out = decode_video_with_device_safety(_GradProbeVae(), torch.zeros(1, 1, 1, 2, 2), device="cpu")
    assert seen_grad == [False]
    assert out.requires_grad is False

    buf = api.LogBuffer(max_lines=50)
    e_auth = buf.add("[auth] Bearer auth enabled for /mcp and /v1/* via H3_API_KEY", source="auth")
    assert "Bearer auth" in e_auth["message"]
    e_tok = buf.add("[auth] Authorization: Bearer AbCdEfGhIjKlMnOpQr123", source="auth")
    assert "AbCdEfGhIjKlMnOpQr123" not in e_tok["message"]
    e_warn = buf.add("FutureWarning: deprecated", level="error", source="stderr")
    assert e_warn["level"] == "warn"
    e_tqdm = buf.add("100%|██████████| 5/5 [00:21<00:00,  4.22s/it]", level="error", source="stderr")
    assert e_tqdm["level"] == "info"
    e_oom = buf.add("torch.OutOfMemoryError: CUDA out of memory.", level="error", source="stderr")
    assert e_oom["level"] == "error"
