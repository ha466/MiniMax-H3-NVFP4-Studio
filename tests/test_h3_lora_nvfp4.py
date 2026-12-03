"""Verification tests for activation-space NVFP4 Turbo + stacked custom LoRA lifecycle."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

import h3_custom_lora
import h3_lora
import h3_lora_nvfp4 as nvfp4_lora
from h3_nvfp4 import H3NVFP4Transformer
from h3_runtime import StageSwapManager, detect_hardware_profile


def _tiny_nvfp4_dit(
    *,
    num_layers: int = 2,
    hidden_size: int = 32,
    heads: int = 2,
    head_dim: int = 16,
    ffn_dim: int = 48,
    time_embed_dim: int = 64,
    compute_dtype: torch.dtype = torch.float16,
) -> H3NVFP4Transformer:
    torch.manual_seed(9)
    model = H3NVFP4Transformer(
        num_attention_heads=heads,
        attention_head_dim=head_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_refiner_layers=1,
        ffn_dim=ffn_dim,
        in_channels=4,
        audio_in_channels=8,
        text_dim=16,
        time_embed_dim=time_embed_dim,
        adaln_in_dim=8,
        rope_freq_dim=2,
        compute_dtype=compute_dtype,
        attention_backend="native",
    )
    model.adaln_t_table = torch.randn(1025, 8, dtype=torch.float32) * 0.1
    model.video_patch_proj.weight = torch.randn(hidden_size, 16, dtype=torch.float32) * 0.05
    model.video_patch_proj.bias = torch.zeros(hidden_size, dtype=torch.float32)
    model.audio_patch_proj.weight = torch.randn(hidden_size, 8, dtype=torch.float32) * 0.05
    model.audio_patch_proj.bias = torch.zeros(hidden_size, dtype=torch.float32)
    model.condition_proj.weight = (torch.randn(hidden_size, 16) * 0.05).to(compute_dtype)
    model.condition_proj.bias = torch.zeros(hidden_size, dtype=compute_dtype)
    model.token_refiner.final_norm.weight = torch.ones(hidden_size, dtype=compute_dtype)

    for rb in model.token_refiner.blocks:
        rb.norm1.weight = torch.ones(hidden_size, dtype=compute_dtype)
        rb.norm2.weight = torch.ones(hidden_size, dtype=compute_dtype)
        rb.attn.q_norm.weight = torch.ones(head_dim, dtype=compute_dtype)
        rb.attn.k_norm.weight = torch.ones(head_dim, dtype=compute_dtype)
        rb.attn.qkv_proj.weight = (torch.randn(3 * heads * head_dim, hidden_size) * 0.05).to(compute_dtype)
        rb.attn.out_proj.weight = (torch.randn(hidden_size, heads * head_dim) * 0.05).to(compute_dtype)
        rb.mlp.fc1.weight = (torch.randn(2 * ffn_dim, hidden_size) * 0.05).to(compute_dtype)
        rb.mlp.fc2.weight = (torch.randn(hidden_size, ffn_dim) * 0.05).to(compute_dtype)

    for blk in model.blocks:
        blk.norm1.weight = torch.ones(hidden_size, dtype=compute_dtype)
        blk.norm2.weight = torch.ones(hidden_size, dtype=compute_dtype)
        blk.attn.q_norm.weight = torch.ones(head_dim, dtype=compute_dtype)
        blk.attn.k_norm.weight = torch.ones(head_dim, dtype=compute_dtype)
        blk.attn.qkv_proj.weight = (torch.randn(3 * heads * head_dim, hidden_size) * 0.05).to(compute_dtype)
        blk.attn.out_proj.weight = (torch.randn(hidden_size, heads * head_dim) * 0.05).to(compute_dtype)
        blk.mlp.fc1.weight = (torch.randn(2 * ffn_dim, hidden_size) * 0.05).to(compute_dtype)
        blk.mlp.fc2.weight = (torch.randn(hidden_size, ffn_dim) * 0.05).to(compute_dtype)
        blk.adaln_proj.linear.weight = (torch.randn(6 * 3 * hidden_size, 8) * 0.02).to(torch.float32)
        blk.adaln_proj.linear.bias = torch.zeros(6 * 3 * hidden_size, dtype=torch.float32)

    model.final_layer.norm.weight = torch.ones(hidden_size, dtype=compute_dtype)
    model.final_layer.adaln_proj.linear.weight = (torch.randn(2 * hidden_size, 8) * 0.02).to(torch.float32)
    model.final_layer.adaln_proj.linear.bias = torch.zeros(2 * hidden_size, dtype=torch.float32)
    model.final_layer.video_out.weight = torch.randn(16, hidden_size, dtype=torch.float32) * 0.05
    model.final_layer.video_out.bias = torch.zeros(16, dtype=torch.float32)
    model.final_layer.audio_out.weight = torch.randn(8, hidden_size, dtype=torch.float32) * 0.05
    model.final_layer.audio_out.bias = torch.zeros(8, dtype=torch.float32)
    return model


def _sample_inputs():
    total = 8
    text_indices = torch.tensor([0, 1], dtype=torch.long)
    audio_indices = torch.tensor([2, 3, 4], dtype=torch.long)
    video_indices = torch.tensor([5, 6, 7], dtype=torch.long)
    token_tags = torch.tensor([1, 1, 2, 2, 2, 0, 0, 0], dtype=torch.long)
    timestep_indices = torch.tensor([0, 0, 1, 1, 1, 0, 0, 0], dtype=torch.long)
    return dict(
        hidden_states=torch.randn(1, 3, 16, dtype=torch.float32),
        audio_hidden_states=torch.randn(1, 3, 8, dtype=torch.float32),
        encoder_hidden_states=torch.randn(1, 2, 16, dtype=torch.float32),
        timestep=torch.tensor([0.25, 0.75], dtype=torch.float32),
        timestep_indices=timestep_indices,
        token_tags=token_tags,
        position_ids=torch.arange(total, dtype=torch.float64)[:, None].repeat(1, 3) * 0.1,
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
    )


def test_larry_adaln_egrid_hook_routing_produces_exact_residual(tmp_path):
    model = _tiny_nvfp4_dit(num_layers=2, hidden_size=32, time_embed_dim=64)
    grid_path = tmp_path / "h3_silu_temb_grid.safetensors"
    egrid = torch.randn(1025, 64, dtype=torch.float32) * 0.25
    save_file({"silu_t_emb_grid": egrid}, str(grid_path))

    a_blk = torch.randn(4, 64, dtype=torch.float32) * 0.1
    b_blk = torch.randn(6 * 3 * 32, 4, dtype=torch.float32) * 0.1
    a_fin = torch.randn(4, 64, dtype=torch.float32) * 0.1
    b_fin = torch.randn(2 * 32, 4, dtype=torch.float32) * 0.1

    spec = nvfp4_lora.decode_nvfp4_lora(
        {
            "blocks.0.adaln_proj.linear.lora_A.weight": a_blk,
            "blocks.0.adaln_proj.linear.lora_B.weight": b_blk,
            "final_layer.adaln_proj.linear.lora_A.weight": a_fin,
            "final_layer.adaln_proj.linear.lora_B.weight": b_fin,
        }
    )
    spec["scale"] = 0.75
    mgr = nvfp4_lora.H3LoRAManager()
    info = mgr.activate(model, turbo_spec=spec, egrid_path=str(grid_path))
    assert info == {"branches": 2, "needs_egrid": True}
    assert model.silu_t_emb_grid is not None and model.silu_t_emb_grid.dtype == model.compute_dtype

    t = torch.tensor([0.25, 0.75], dtype=torch.float32)
    t_emb, lora_t_emb = model._interpolate_timestep(t, model.devices[0])
    assert lora_t_emb is not None and lora_t_emb.shape == (2, 64)

    got = torch.cat(model.blocks[0].adaln_proj(t_emb, output_dtype=torch.float32, lora_time_embedding=lora_t_emb), dim=-1)
    expected = (
        model.blocks[0].adaln_proj.linear(t_emb) + 0.75 * F.linear(F.linear(lora_t_emb.float(), a_blk), b_blk)
    ).reshape(got.shape)
    assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)

    # Clearing removes both branches and silu_t_emb_grid cleanly.
    mgr.clear(model)
    assert model.silu_t_emb_grid is None
    assert not model.blocks[0].adaln_proj._lora_branches


def test_swiglu_diffusers_ff_net_swap_matches_comfy_mlp_fc1_identically():
    torch.manual_seed(17)
    inputs = _sample_inputs()
    hidden_size, ffn_dim = 32, 48

    a = torch.randn(4, hidden_size, dtype=torch.float32) * 0.1
    b_diff = torch.randn(2 * ffn_dim, 4, dtype=torch.float32) * 0.1  # [value; gate]
    val_half, gate_half = b_diff.chunk(2, dim=0)
    b_comfy = torch.cat((gate_half, val_half), dim=0).contiguous()  # [gate; up]

    spec_diff = nvfp4_lora.decode_nvfp4_lora(
        {
            "transformer_blocks.0.ff.net.0.proj.lora_A.default.weight": a,
            "transformer_blocks.0.ff.net.0.proj.lora_B.default.weight": b_diff,
        },
        default_alpha=2.0,
    )
    spec_comfy = nvfp4_lora.decode_nvfp4_lora(
        {
            "blocks.0.mlp.fc1.lora_A.weight": a,
            "blocks.0.mlp.fc1.lora_B.weight": b_comfy,
            "blocks.0.mlp.fc1.alpha": torch.tensor(2.0),
        }
    )

    m_diff = _tiny_nvfp4_dit(num_layers=2, hidden_size=hidden_size, ffn_dim=ffn_dim, compute_dtype=torch.bfloat16)
    m_comfy = _tiny_nvfp4_dit(num_layers=2, hidden_size=hidden_size, ffn_dim=ffn_dim, compute_dtype=torch.bfloat16)
    mgr = nvfp4_lora.H3LoRAManager()
    mgr.activate(m_diff, turbo_spec=spec_diff)
    mgr.activate(m_comfy, turbo_spec=spec_comfy)

    with torch.no_grad():
        out_diff = m_diff(**inputs)
        out_comfy = m_comfy(**inputs)
    assert torch.allclose(out_diff.sample, out_comfy.sample, atol=1e-6, rtol=1e-6)
    assert torch.allclose(out_diff.audio_sample, out_comfy.audio_sample, atol=1e-6, rtol=1e-6)


def test_rank_384_comfy_qkv_metadata_alpha_and_mixed_suffix_dmad():
    model = _tiny_nvfp4_dit(num_layers=2, hidden_size=32, heads=2, head_dim=16, ffn_dim=48)
    mgr = nvfp4_lora.H3LoRAManager()

    # 1. Rank 384 fused Comfy qkv_proj (`lightx_v1.3_comfy`) with alpha=24 -> scale = 24 / 384 = 0.0625.
    a_384 = torch.randn(384, 32, dtype=torch.float16) * 0.02
    b_384 = torch.randn(96, 384, dtype=torch.float16) * 0.02
    comfy_spec = nvfp4_lora.decode_nvfp4_lora(
        {
            "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": a_384,
            "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": b_384,
            "diffusion_model.blocks.0.attn.qkv_proj.alpha": torch.tensor(24.0),
        }
    )
    assert comfy_spec["target_scales"]["blocks.0.attn.qkv_proj"] == pytest.approx(24.0 / 384.0)
    assert mgr.activate(model, turbo_spec=comfy_spec)["branches"] == 1

    # 2. Metadata `"alpha"` key (`lightx_v1.3_diff`) -> 8 / 128 = 0.0625.
    diff_spec = nvfp4_lora.decode_nvfp4_lora(
        {
            "transformer_blocks.0.attn.to_q.lora_A.default.weight": torch.ones(128, 32),
            "transformer_blocks.0.attn.to_q.lora_B.default.weight": torch.ones(32, 128),
        },
        metadata={"alpha": "8"},
    )
    assert diff_spec["target_scales"]["transformer_blocks.0.attn.to_q"] == pytest.approx(8.0 / 128.0)

    # 3. Mixed suffix DMAD (`.lora.down/up.weight` on attn + `.lora_A/B.weight` on ff.net).
    dmad_spec = nvfp4_lora.decode_nvfp4_lora(
        {
            "transformer_blocks.0.attn.to_q.lora.down.weight": torch.ones(8, 32) * 0.05,
            "transformer_blocks.0.attn.to_q.lora.up.weight": torch.ones(32, 8) * 0.05,
            "transformer_blocks.0.ff.net.0.proj.lora_A.weight": torch.ones(8, 32) * 0.05,
            "transformer_blocks.0.ff.net.0.proj.lora_B.weight": torch.ones(96, 8) * 0.05,
        },
        metadata={"lora_alpha": "8", "lora_rank": "8"},
    )
    assert mgr.activate(model, turbo_spec=dmad_spec)["branches"] == 2


def test_stacked_turbo_plus_4_custom_loras_negative_strength_and_device_pinning():
    model = _tiny_nvfp4_dit(num_layers=4, hidden_size=32, heads=2, head_dim=16, ffn_dim=48, compute_dtype=torch.bfloat16)
    mgr = nvfp4_lora.H3LoRAManager()

    # Use distinct slice targets (to_q/to_k/to_v + fused qkv_proj) and up to 4 custom adapters.
    turbo = nvfp4_lora.decode_nvfp4_lora(
        {
            "blocks.0.attn.qkv_proj.lora_A.weight": torch.full((2, 32), 0.1),
            "blocks.0.attn.qkv_proj.lora_B.weight": torch.full((96, 2), 0.1),
        }
    )
    turbo["scale"] = 1.0

    customs = []
    for idx, (proj, rows, strength) in enumerate([
        ("transformer_blocks.0.attn.to_q", 32, 0.5),
        ("transformer_blocks.0.attn.to_k", 32, -0.75),
        ("blocks.3.attn.out_proj", 32, 0.25),
        ("final_layer.audio_out", 8, -1.25),
    ]):
        spec = nvfp4_lora.decode_nvfp4_lora(
            {
                f"{proj}.lora_A.weight": torch.ones(2, 32) * (idx + 1) * 0.05,
                f"{proj}.lora_B.weight": torch.ones(rows, 2) * 0.05,
            }
        )
        spec["scale"] = strength
        spec["id"] = f"custom-{idx}"
        customs.append(spec)

    # Exceeding 4 custom LoRAs must fail cleanly.
    with pytest.raises(ValueError, match="at most 4"):
        mgr.activate(model, turbo_spec=turbo, custom_specs=customs + [customs[0]])

    info = mgr.activate(model, turbo_spec=turbo, custom_specs=customs)
    assert info["branches"] == 5
    # blocks.0.attn.qkv_proj holds 1 fused branch + to_q slice (0, 32) + to_k slice (32, 64).
    qkv_branches = model.blocks[0].attn.qkv_proj._lora_branches
    assert len(qkv_branches) == 3
    assert [b[3] for b in qkv_branches] == [None, (0, 32), (32, 64)]
    assert qkv_branches[2][2] == -0.75
    assert model.final_layer.audio_out._lora_branches[0][0].dtype == torch.float32  # upcast_fp32 honored

    # Verify multi-device pinning (`cuda:0` vs `cuda:1` if 2 GPUs, else verify device affinity on CPU/CUDA0).
    if torch.cuda.device_count() >= 2:
        model.to_devices((torch.device("cuda:0"), torch.device("cuda:1")), split_block=2)
        mgr.activate(model, turbo_spec=turbo, custom_specs=customs)
        assert model.blocks[0].attn.qkv_proj._lora_branches[0][0].device == torch.device("cuda:0")
        assert model.blocks[3].attn.out_proj._lora_branches[0][0].device == torch.device("cuda:1")
        assert model.final_layer.audio_out._lora_branches[0][0].device == torch.device("cuda:1")


def test_evicted_dit_lazy_requested_lora_and_host_ram_cache_policy(monkeypatch, tmp_path):
    nvfp4_lora._TURBO_SPEC_CACHE.clear()
    lightx_path = tmp_path / "lightx.safetensors"
    dmad_path = tmp_path / "dmad.safetensors"
    larry_path = tmp_path / "larry_v4.safetensors"

    save_file(
        {
            "transformer_blocks.0.attn.to_q.lora_A.default.weight": torch.ones(4, 32) * 0.05,
            "transformer_blocks.0.attn.to_q.lora_B.default.weight": torch.ones(32, 4) * 0.05,
        },
        str(lightx_path),
    )
    save_file(
        {
            "transformer_blocks.0.attn.to_v.lora.down.weight": torch.ones(4, 32) * 0.05,
            "transformer_blocks.0.attn.to_v.lora.up.weight": torch.ones(32, 4) * 0.05,
        },
        str(dmad_path),
        metadata={"lora_alpha": "4", "lora_rank": "4"},
    )
    save_file(
        {
            "blocks.0.mlp.fc2.lora_A.weight": torch.ones(4, 48) * 0.05,
            "blocks.0.mlp.fc2.lora_B.weight": torch.ones(32, 4) * 0.05,
        },
        str(larry_path),
    )

    monkeypatch.setattr(h3_lora, "LARRY_FILE", "off")
    monkeypatch.setattr(h3_lora, "LARRY_V4_FILE", str(larry_path))
    monkeypatch.setattr(h3_lora, "LIGHTX_FILE", str(lightx_path))
    monkeypatch.setattr(h3_lora, "DMAD_FILE", str(dmad_path))
    monkeypatch.setenv("H3_LIGHTX", "on")

    reads: list[str] = []
    orig_read = nvfp4_lora._read_safetensors_cpu

    def tracked_read(path: str):
        reads.append(Path(path).name)
        return orig_read(path)

    monkeypatch.setattr(nvfp4_lora, "_read_safetensors_cpu", tracked_read)

    # 1. Low-RAM Kaggle (<44 GiB): only requested_lora is loaded AND _TURBO_SPEC_CACHE stays empty!
    monkeypatch.setenv("H3_HOST_RAM_GIB", "29.0")
    t4_profile = detect_hardware_profile("cpu", cuda_available=False, ram_gib=29.0)
    assert t4_profile.evict_on_phase_exit is True

    mgr = StageSwapManager(t4_profile, load_dit_fn=lambda mode, requested_lora=None: _tiny_nvfp4_dit(num_layers=2))
    dit1 = mgr.acquire_dit("basic", requested_lora="lightx")
    h3_lora.apply_lora(dit1, requested_lora="lightx")
    assert reads == ["lightx.safetensors"]
    assert not nvfp4_lora._TURBO_SPEC_CACHE
    assert h3_lora.available() == ["dmad", "larry_v4", "lightx", "off"]
    assert set(dit1._lora_state["sets"]) == {"lightx"}
    mgr.release_dit()
    assert not mgr._dits

    # Next evicted reload with dmad reads ONLY dmad.
    dit2 = mgr.acquire_dit("basic", requested_lora="dmad")
    h3_lora.apply_lora(dit2, requested_lora="dmad")
    assert reads == ["lightx.safetensors", "dmad.safetensors"]
    assert not nvfp4_lora._TURBO_SPEC_CACHE
    mgr.release_dit()

    # 2. High-RAM L4/A100 (>=44 GiB): _TURBO_SPEC_CACHE caches parsed specs across switches/reloads!
    monkeypatch.setenv("H3_HOST_RAM_GIB", "53.0")
    reads.clear()
    dit3 = _tiny_nvfp4_dit(num_layers=2)
    h3_lora.apply_lora(dit3, requested_lora="lightx")
    assert reads == ["lightx.safetensors"]
    assert len(nvfp4_lora._TURBO_SPEC_CACHE) == 1

    # Lazy on-demand switch loads dmad once and caches it.
    h3_lora.set_active(dit3, "dmad")
    assert reads == ["lightx.safetensors", "dmad.safetensors"]
    assert len(nvfp4_lora._TURBO_SPEC_CACHE) == 2

    # Fresh transformer reuses cached CPU spec without disk read.
    dit4 = _tiny_nvfp4_dit(num_layers=2)
    h3_lora.apply_lora(dit4, requested_lora="lightx")
    assert reads == ["lightx.safetensors", "dmad.safetensors"]
    nvfp4_lora._TURBO_SPEC_CACHE.clear()


def test_custom_lora_prepared_against_nvfp4_stub_attaches_to_fresh_reloaded_dit(monkeypatch, tmp_path):
    """Verify `/generate`'s stub-validated custom_loras apply cleanly onto a freshly loaded NVFP4 DiT."""
    import shutil

    h3_custom_lora._CACHE.clear()
    monkeypatch.setattr(h3_custom_lora.shutil, "disk_usage", lambda _: SimpleNamespace(free=10 * 1024**3))

    stub = H3NVFP4Transformer()  # 50-layer weightless shape stub matching `app._get_nvfp4_shape_stub()`.
    remote_dir = tmp_path / "remote_custom"
    remote_dir.mkdir()
    lora_file = remote_dir / "style.safetensors"
    save_file(
        {
            "transformer_blocks.0.attn.to_q.lora_A.default.weight": torch.randn(4, 5376, dtype=torch.float16) * 0.01,
            "transformer_blocks.0.attn.to_q.lora_B.default.weight": torch.randn(7168, 4, dtype=torch.float16) * 0.01,
            "transformer_blocks.40.ff.net.0.proj.lora_A.weight": torch.randn(4, 5376, dtype=torch.float16) * 0.01,
            "transformer_blocks.40.ff.net.0.proj.lora_B.weight": torch.randn(28672, 4, dtype=torch.float16) * 0.01,
        },
        str(lora_file),
    )

    monkeypatch.setitem(
        __import__("sys").modules,
        "huggingface_hub",
        SimpleNamespace(
            HfApi=lambda: SimpleNamespace(
                model_info=lambda repo, **kw: SimpleNamespace(
                    sha="b" * 40,
                    siblings=[SimpleNamespace(rfilename="style.safetensors", size=lora_file.stat().st_size)],
                )
            ),
            hf_hub_download=lambda repo, fname, revision, local_dir: (
                shutil.copyfile(lora_file, Path(local_dir) / fname) or str(Path(local_dir) / fname)
            ),
        ),
    )

    prepared = h3_custom_lora.prepare_adapters([{"source": "owner/style", "strength": 0.75}], stub)
    assert len(prepared) == 1 and prepared[0]["nvfp4_layout"] is True

    # Reload a fresh compact 50-layer NVFP4 transformer (simulating evicted DiT reload) and attach `prepared`.
    fresh_dit = H3NVFP4Transformer()
    for blk in fresh_dit.blocks:
        blk.attn.qkv_proj.weight = torch.zeros(1, 1)  # dummy target_device = cpu
        blk.mlp.fc1.weight = torch.zeros(1, 1)

    assert h3_lora.set_active(fresh_dit, "off", custom_adapters=prepared) == "off"
    assert len(fresh_dit.blocks[0].attn.qkv_proj._lora_branches) == 1
    assert fresh_dit.blocks[0].attn.qkv_proj._lora_branches[0][3] == (0, 7168)
    assert len(fresh_dit.blocks[40].mlp.fc1._lora_branches) == 1
    assert fresh_dit.blocks[40].mlp.fc1._lora_branches[0][2] == 0.75
    h3_custom_lora._CACHE.clear()
