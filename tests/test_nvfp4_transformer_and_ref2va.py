"""Verification tests for pruned 1,132-key H3NVFP4Transformer, Ref2VA layout, split, and H3StepCache."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from h3_nvfp4 import H3NVFP4Transformer, H3StepCache, load_nvfp4_transformer
from h3_nvfp4_ops import to_blocked_u8
from h3_runtime import detect_hardware_profile


def _fake_nvfp4_tensors(prefix: str, out_features: int, in_features: int) -> dict[str, torch.Tensor]:
    """Build deterministic valid NVFP4 tensors (`weight`, `weight_scale`, `weight_scale_2`, `comfy_quant`)."""
    assert in_features % 16 == 0
    qw = torch.randint(0, 256, (out_features, in_features // 2), dtype=torch.uint8)
    raw_scale = torch.full((out_features, in_features // 16), 0x38, dtype=torch.uint8)  # FP8 1.0
    blocked = to_blocked_u8(raw_scale, flatten=False).view(torch.float8_e4m3fn)
    s2 = torch.tensor(0.05, dtype=torch.float32)
    cq = torch.tensor(list(json.dumps({"format": "nvfp4"}).encode("utf-8")), dtype=torch.uint8)
    return {
        f"{prefix}.weight": qw,
        f"{prefix}.weight_scale": blocked,
        f"{prefix}.weight_scale_2": s2,
        f"{prefix}.comfy_quant": cq,
    }


def build_synthetic_pruned_dit(
    path: Path,
    *,
    num_layers: int = 50,
    num_refiner_layers: int = 2,
    hidden_size: int = 32,
    heads: int = 2,
    head_dim: int = 16,
    ffn_dim: int = 64,
    in_channels: int = 4,
    audio_in_channels: int = 8,
    text_dim: int = 16,
    rope_freq_dim: int = 2,
    adaln_in_dim: int = 8,
) -> dict[str, torch.Tensor]:
    """Generate a synthetic pruned NVFP4 DiT checkpoint matching the exact 1,132-key schema."""
    torch.manual_seed(123)
    inner_dim = heads * head_dim
    vid_patch_dim = in_channels * 4
    tensors: dict[str, torch.Tensor] = {
        "video_patch_proj.weight": torch.randn(hidden_size, vid_patch_dim, dtype=torch.float32) * 0.05,
        "video_patch_proj.bias": torch.zeros(hidden_size, dtype=torch.float32),
        "audio_patch_proj.weight": torch.randn(hidden_size, audio_in_channels, dtype=torch.float32) * 0.05,
        "audio_patch_proj.bias": torch.zeros(hidden_size, dtype=torch.float32),
        "condition_proj.weight": (torch.randn(hidden_size, text_dim) * 0.05).to(torch.bfloat16),
        "condition_proj.bias": torch.zeros(hidden_size, dtype=torch.bfloat16),
        "adaln_t_table": torch.randn(1025, adaln_in_dim, dtype=torch.float32) * 0.1,
        "rope.inv_freq": 1.0 / (10000.0 ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim))),
        "token_refiner.final_norm.weight": torch.ones(hidden_size, dtype=torch.bfloat16),
        "final_layer.norm.weight": torch.ones(hidden_size, dtype=torch.bfloat16),
        "final_layer.adaln_proj.linear.weight": (torch.randn(2 * hidden_size, adaln_in_dim) * 0.02).to(torch.float16),
        "final_layer.adaln_proj.linear.bias": torch.zeros(2 * hidden_size, dtype=torch.float16),
        "final_layer.video_out.weight": torch.randn(vid_patch_dim, hidden_size, dtype=torch.float32) * 0.05,
        "final_layer.video_out.bias": torch.zeros(vid_patch_dim, dtype=torch.float32),
        "final_layer.audio_out.weight": torch.randn(audio_in_channels, hidden_size, dtype=torch.float32) * 0.05,
        "final_layer.audio_out.bias": torch.zeros(audio_in_channels, dtype=torch.float32),
    }

    for r in range(num_refiner_layers):
        rp = f"token_refiner.blocks.{r}"
        tensors[f"{rp}.norm1.weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
        tensors[f"{rp}.norm2.weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
        tensors[f"{rp}.attn.q_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        tensors[f"{rp}.attn.k_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        tensors[f"{rp}.attn.qkv_proj.weight"] = (torch.randn(3 * inner_dim, hidden_size) * 0.05).to(torch.bfloat16)
        tensors[f"{rp}.attn.out_proj.weight"] = (torch.randn(hidden_size, inner_dim) * 0.05).to(torch.bfloat16)
        tensors[f"{rp}.mlp.fc1.weight"] = (torch.randn(2 * ffn_dim, hidden_size) * 0.05).to(torch.bfloat16)
        tensors[f"{rp}.mlp.fc2.weight"] = (torch.randn(hidden_size, ffn_dim) * 0.05).to(torch.bfloat16)

    for b in range(num_layers):
        bp = f"blocks.{b}"
        tensors[f"{bp}.norm1.weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
        tensors[f"{bp}.norm2.weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
        tensors[f"{bp}.attn.q_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        tensors[f"{bp}.attn.k_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        tensors.update(_fake_nvfp4_tensors(f"{bp}.attn.qkv_proj", 3 * inner_dim, hidden_size))
        tensors.update(_fake_nvfp4_tensors(f"{bp}.attn.out_proj", hidden_size, inner_dim))
        tensors.update(_fake_nvfp4_tensors(f"{bp}.mlp.fc1", 2 * ffn_dim, hidden_size))
        tensors.update(_fake_nvfp4_tensors(f"{bp}.mlp.fc2", hidden_size, ffn_dim))
        tensors[f"{bp}.adaln_proj.linear.weight"] = (torch.randn(6 * 3 * hidden_size, adaln_in_dim) * 0.02).to(torch.float16)
        tensors[f"{bp}.adaln_proj.linear.bias"] = torch.zeros(6 * 3 * hidden_size, dtype=torch.float16)

    save_file(tensors, str(path))
    return tensors


def _build_t2va_inputs(
    *,
    n_txt: int = 3,
    n_aud: int = 4,
    n_vid: int = 6,
    vid_dim: int = 16,
    aud_dim: int = 8,
    txt_dim: int = 16,
    pad_tail: int = 0,
) -> dict[str, torch.Tensor]:
    total = n_txt + n_aud + n_vid + pad_tail
    text_indices = torch.arange(0, n_txt, dtype=torch.long)
    audio_indices = torch.arange(n_txt, n_txt + n_aud, dtype=torch.long)
    video_indices = torch.arange(n_txt + n_aud, n_txt + n_aud + n_vid, dtype=torch.long)
    token_tags = torch.full((total,), -1, dtype=torch.long)
    token_tags[text_indices] = 1
    token_tags[audio_indices] = 2
    token_tags[video_indices] = 0
    return {
        "hidden_states": torch.randn(1, n_vid, vid_dim, dtype=torch.float32),
        "audio_hidden_states": torch.randn(1, n_aud, aud_dim, dtype=torch.float32),
        "encoder_hidden_states": torch.randn(1, n_txt, txt_dim, dtype=torch.float32),
        "timestep": torch.tensor([0.25, 0.75], dtype=torch.float32),
        "timestep_indices": torch.cat(
            (
                torch.zeros(n_txt, dtype=torch.long),
                torch.ones(n_aud, dtype=torch.long),
                torch.zeros(n_vid + pad_tail, dtype=torch.long),
            )
        ),
        "token_tags": token_tags,
        "position_ids": torch.arange(total, dtype=torch.float64)[:, None].repeat(1, 3) * 0.1,
        "video_indices": video_indices,
        "audio_indices": audio_indices,
        "text_indices": text_indices,
    }


def test_pruned_1132_key_schema_loads_and_runs_in_fp16_and_bf16(tmp_path):
    ckpt = tmp_path / "minimax_h3_fl2va_pruned_nvfp4.safetensors"
    tensors = build_synthetic_pruned_dit(ckpt, num_layers=50, num_refiner_layers=2)
    assert len(tensors) == 1132

    t4_prof = detect_hardware_profile(
        "kaggle_t4x2",
        cuda_available=True,
        device_count=2,
        device_props_fn=lambda _: {"major": 7, "minor": 5, "total_memory": 15 * 1024**3},
        cuda_version="12.4",
        ram_gib=29.0,
    )
    l4_prof = detect_hardware_profile(
        "colab_l4",
        cuda_available=True,
        device_count=1,
        device_props_fn=lambda _: {"major": 8, "minor": 9, "total_memory": 23 * 1024**3},
        cuda_version="12.4",
        ram_gib=53.0,
    )

    for prof, expected_dtype in ((t4_prof, torch.float16), (l4_prof, torch.bfloat16)):
        model = load_nvfp4_transformer(
            str(ckpt),
            prof,
            devices=(torch.device("cpu"),),
            dit_split_block=None,
            mlp_chunk_tokens=4,
        )
        assert model.compute_dtype == expected_dtype
        assert model.adaln_t_table.dtype == torch.float32
        assert model.rope.inv_freq.dtype == torch.float32
        assert model.final_layer.adaln_proj.linear.weight.dtype == torch.float32

        inputs = _build_t2va_inputs(pad_tail=2)
        with torch.no_grad():
            out = model(**inputs)
        assert out.sample.shape == (1, 6, 16) and out.sample.dtype == torch.float32
        assert out.audio_sample.shape == (1, 4, 8) and out.audio_sample.dtype == torch.float32
        assert torch.isfinite(out.sample).all() and torch.isfinite(out.audio_sample).all()

        # Verify MLP sequence chunking produces identical outputs to unchunked evaluation.
        for blk in model.blocks:
            blk.mlp.chunk_tokens = 0
        with torch.no_grad():
            unchunked = model(**inputs)
        assert torch.allclose(out.sample, unchunked.sample, atol=1e-5, rtol=1e-5)


def test_ref2va_multi_discontinuity_layout_masks_all_condition_video_rows(tmp_path):
    ckpt = tmp_path / "minimax_h3_ref2va_pruned_nvfp4.safetensors"
    build_synthetic_pruned_dit(ckpt, num_layers=4, num_refiner_layers=1)
    prof = detect_hardware_profile("cpu", cuda_available=False, ram_gib=30.0)
    model = load_nvfp4_transformer(str(ckpt), prof, compute_dtype=torch.bfloat16, devices=(torch.device("cpu"),))

    # Packed sequence with TWO video-index gaps:
    # [text(3) | ref_img_0(2) | ref_aud_0(2) | ref_vid_1_aud(2) | ref_vid_1_vid(3) | ref_img_2(2) | target_aud(3) | target_vid(4)]
    text_indices = torch.arange(0, 3, dtype=torch.long)
    video_indices = torch.tensor([3, 4, 9, 10, 11, 12, 13, 17, 18, 19, 20], dtype=torch.long)
    audio_indices = torch.tensor([5, 6, 7, 8, 14, 15, 16], dtype=torch.long)
    total = 21

    token_tags = torch.empty(total, dtype=torch.long)
    token_tags[text_indices] = 1
    token_tags[video_indices] = 0
    token_tags[audio_indices] = 2

    timestep_indices = torch.zeros(total, dtype=torch.long)
    timestep_indices[video_indices[:7]] = 2  # t=0.999 condition video
    timestep_indices[audio_indices[:4]] = 3  # t=1.0 reference audio
    timestep_indices[audio_indices[4:]] = 1  # t=0.4 target audio

    with torch.no_grad():
        vid_out, aud_out = model(
            hidden_states=torch.randn(1, len(video_indices), 16, dtype=torch.float32),
            audio_hidden_states=torch.randn(1, len(audio_indices), 8, dtype=torch.float32),
            encoder_hidden_states=torch.randn(1, len(text_indices), 16, dtype=torch.float32),
            timestep=torch.tensor([0.2, 0.4, 0.999, 1.0], dtype=torch.float32),
            timestep_indices=timestep_indices,
            token_tags=token_tags,
            position_ids=torch.arange(total, dtype=torch.float64)[:, None].repeat(1, 3) * 0.1,
            video_indices=video_indices,
            audio_indices=audio_indices,
            text_indices=text_indices,
            return_dict=False,
        )

    # All 7 condition video rows (2 + 3 + 2) precede target_aud -> _condition_video_rows == 7 (NOT 2!).
    assert model._condition_video_rows == 7
    assert torch.equal(vid_out[:, :7], torch.zeros_like(vid_out[:, :7]))
    assert torch.any(vid_out[:, 7:] != 0.0)
    assert aud_out.shape == (1, len(audio_indices), 8)


def test_split_pipeline_and_step_cache_hits_misses_and_step_index(tmp_path):
    ckpt = tmp_path / "split_dit.safetensors"
    build_synthetic_pruned_dit(ckpt, num_layers=6, num_refiner_layers=1)
    prof = detect_hardware_profile("cpu", cuda_available=False, ram_gib=30.0)
    model = load_nvfp4_transformer(
        str(ckpt),
        prof,
        compute_dtype=torch.float16,
        devices=(torch.device("cpu"),),
        cache_dit_enabled=True,
    )

    # Simulate a 2-device split at block 3 (using distinct logical devices if CUDA>=2, else mocked split boundary on CPU).
    model.devices = (torch.device("cpu"), torch.device("cpu:0" if hasattr(torch.device("cpu"), "type") else "cpu"))
    # Test explicit split_block boundary execution via to_devices with 2 CUDA devices if available, or split_block=3 on CPU.
    if torch.cuda.device_count() >= 2:
        model.to_devices((torch.device("cuda:0"), torch.device("cuda:1")), split_block=3)
        assert model.split_block == 3
        dev0_inputs = {k: v.cuda(0) for k, v in _build_t2va_inputs().items()}
    else:
        model.devices = (torch.device("cpu"), torch.device("cpu"))
        model.split_block = 3
        dev0_inputs = _build_t2va_inputs()

    # 1. Cache active (`Balanced`, 12 steps, active_lora="off"): miss on step 0, hit on step 1 for close input, cap at 2 consecutive hits.
    model.begin_request(total_steps=12, active_lora="off", cache_mode="Balanced")
    assert model._step_cache.active is True
    with torch.no_grad():
        out0 = model(**dev0_inputs)
        assert model._last_cache_hit is False
        assert model._step_cache.misses == 1 and model._step_cache.step_index == 1

        out1 = model(**dev0_inputs)
        assert model._last_cache_hit is True
        assert model._step_cache.hits == 1 and model._step_cache.step_index == 2
        assert torch.allclose(out1.sample, out0.sample, atol=1e-4, rtol=1e-4)

        _ = model(**dev0_inputs)
        assert model._last_cache_hit is True and model._step_cache.consecutive_hits == 2

        # 3rd consecutive hit is suppressed by max_consecutive_hits=2.
        _ = model(**dev0_inputs)
        assert model._last_cache_hit is False and model._step_cache.consecutive_hits == 0

    # 2. Turbo LoRA forces Exact mode (cache inactive), AND step_index must still advance every forward!
    model.begin_request(total_steps=12, active_lora="lightx", cache_mode="Balanced")
    assert model._step_cache.active is False
    with torch.no_grad():
        for expected_step in range(1, 13):
            model(**dev0_inputs)
            assert model._step_cache.step_index == expected_step

    # 3. `to("cpu")` resets devices & split_block, clears cache, and keeps FP32 tables intact even with `.to(torch.float16)`.
    model.to("cpu")
    assert model.devices == (torch.device("cpu"),) and model.split_block is None
    assert model._step_cache.prev_b0_delta is None and model._step_cache.step_index == 0
    model.to(torch.float16)
    assert model.adaln_t_table.dtype == torch.float32
    assert model.rope.inv_freq.dtype == torch.float32
    assert model.compute_dtype == torch.float16


def test_h3_step_cache_unit_transitions():
    cache = H3StepCache()
    cache.configure(enabled=True, total_steps=10, active_lora="off", cache_mode="Balanced")
    assert cache.active is True
    delta = torch.ones(1, 4, 8)
    tail = torch.full((1, 4, 8), 2.0)

    assert not cache.should_hit(delta)  # step 0 cannot hit
    cache.record_miss(delta, tail)
    assert cache.step_index == 1 and cache.misses == 1

    assert cache.should_hit(delta * 1.02)  # rel diff 0.02 < 0.08
    cache.record_hit()
    assert cache.step_index == 2 and cache.hits == 1 and cache.consecutive_hits == 1

    assert not cache.should_hit(delta * 1.5)  # rel diff 0.50 >= 0.08
    cache.step_index = 9  # terminal step total_steps - 1 cannot hit
    assert not cache.should_hit(delta)
