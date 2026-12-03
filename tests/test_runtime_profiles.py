"""Verification tests for hardware profiles, StageSwapManager, config snapshots, h3_compat, and launch CLI."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

import colab_kaggle_launch as launcher
import h3_compat
import h3_runtime
from h3_runtime import StageSwapManager, detect_hardware_profile, ensure_config_snapshot
from test_app_contract import load_functions


class _MockDeviceModule(nn.Module):
    """Lightweight CPU module recording `.to(...)` moves for single-device StageSwapManager tests."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name
        self.moves: list[tuple[str, Any]] = []
        self.register_buffer("buf", torch.zeros(1), persistent=True)

    def to(self, *args, **kwargs):
        dev, *_ = torch._C._nn._parse_to(*args, **kwargs)
        self.moves.append(("to", str(dev)))
        return self


class _MockSplitModule(_MockDeviceModule):
    """Split-capable mock recording `.to_devices(...)` placements alongside `.to(...)` moves."""

    def to_devices(self, devices, split_block=None):
        self.moves.append(("to_devices", (tuple(str(d) for d in devices), split_block)))
        return self


def test_detect_hardware_profile_across_all_supported_profiles(monkeypatch):
    for key in (
        "H3_PROFILE", "H3_EVICT_ON_PHASE_EXIT", "H3_MLP_CHUNK_TOKENS",
        "H3_VAE_TILE_SIZE", "H3_CACHE_DIT",
    ):
        monkeypatch.delenv(key, raising=False)

    # 1. Kaggle T4 2x (SM 7.5, 2x 15 GiB, ~29 GiB RAM, CUDA 12.4).
    t4 = detect_hardware_profile(
        cuda_available=True,
        device_count=2,
        device_props_fn=lambda _: {"major": 7, "minor": 5, "total_memory": int(15.0 * 1024**3)},
        cuda_version="12.4",
        ram_gib=29.0,
        native_nvfp4_probe=lambda *_: True,
    )
    assert t4.name == "kaggle_t4x2"
    assert t4.compute_dtype == torch.float16
    assert t4.attention_backend == "_native_efficient"
    assert t4.use_native_nvfp4 is False
    assert t4.evict_on_phase_exit is True
    assert t4.dit_split_block == 22
    assert t4.qwen_split_layer == 25
    assert t4.mlp_chunk_tokens == 16384
    assert t4.vae_tile_size == 256

    # 2. Colab L4 (SM 8.9, 22.5 GiB, 53 GiB RAM, CUDA 12.4).
    l4 = detect_hardware_profile(
        cuda_available=True,
        device_count=1,
        device_props_fn=lambda _: {"major": 8, "minor": 9, "total_memory": int(22.5 * 1024**3)},
        cuda_version="12.4",
        ram_gib=53.0,
        native_nvfp4_probe=lambda *_: True,
    )
    assert l4.name == "colab_l4"
    assert l4.compute_dtype == torch.bfloat16
    assert l4.attention_backend == "_native_cudnn"
    assert l4.use_native_nvfp4 is False
    assert l4.evict_on_phase_exit is False
    assert l4.keep_dit_resident is False
    assert l4.allow_dual_dit_resident is False
    assert l4.mlp_chunk_tokens == 24576
    assert l4.vae_tile_size == 384

    # 3. Colab A100 40 GB & 80 GB.
    a40 = detect_hardware_profile(
        cuda_available=True,
        device_count=1,
        device_props_fn=lambda _: {"major": 8, "minor": 0, "total_memory": int(39.5 * 1024**3)},
        cuda_version="12.4",
        ram_gib=83.0,
    )
    assert a40.name == "colab_a100_40"
    assert a40.keep_dit_resident is True
    assert a40.keep_conditioner_resident is False

    a80 = detect_hardware_profile(
        cuda_available=True,
        device_count=1,
        device_props_fn=lambda _: {"major": 8, "minor": 0, "total_memory": int(79.2 * 1024**3)},
        cuda_version="12.4",
        ram_gib=167.0,
    )
    assert a80.name == "colab_a100_80"
    assert a80.keep_dit_resident is True
    assert a80.keep_conditioner_resident is True
    assert a80.allow_dual_dit_resident is True

    # 4. Colab G4 Blackwell: native W4A4 active on CUDA 13+, falls back cleanly on CUDA 12.x.
    g4_cu13 = detect_hardware_profile(
        cuda_available=True,
        device_count=1,
        device_props_fn=lambda _: {"major": 12, "minor": 0, "total_memory": int(95.0 * 1024**3)},
        cuda_version="13.0",
        ram_gib=177.0,
        native_nvfp4_probe=lambda *_: True,
    )
    assert g4_cu13.name == "colab_g4"
    assert g4_cu13.use_native_nvfp4 is True
    assert g4_cu13.allow_dual_dit_resident is True

    g4_cu12 = detect_hardware_profile(
        cuda_available=True,
        device_count=1,
        device_props_fn=lambda _: {"major": 12, "minor": 0, "total_memory": int(95.0 * 1024**3)},
        cuda_version="12.8",
        ram_gib=177.0,
        native_nvfp4_probe=lambda *_: True,
    )
    assert g4_cu12.name == "colab_g4"
    assert g4_cu12.use_native_nvfp4 is False


def test_stage_swap_manager_kaggle_eviction_and_l4_single_dit_residency(monkeypatch):
    # Prevent actual torch.device("cuda:...") validation issues on CPU-only machines inside .to() by using _MockDeviceModule.
    # 1. Kaggle T4 2x: low RAM evicts every phase cleanly.
    t4 = detect_hardware_profile(
        cuda_available=True,
        device_count=2,
        device_props_fn=lambda _: {"major": 7, "minor": 5, "total_memory": int(15.0 * 1024**3)},
        cuda_version="12.4",
        ram_gib=29.0,
    )
    loads: list[tuple[str, Any]] = []
    mgr = StageSwapManager(
        t4,
        load_conditioner_fn=lambda: (loads.append(("cond", None)) or (_MockSplitModule("qwen"), "tok", "proc")),
        load_dit_fn=lambda mode, requested_lora=None: (loads.append(("dit", (mode, requested_lora))) or _MockSplitModule(f"dit:{mode}")),
        load_video_vae_fn=lambda: (loads.append(("vvae", None)) or _MockDeviceModule("vvae")),
        load_audio_vae_fn=lambda: (loads.append(("avae", None)) or _MockDeviceModule("avae")),
    )

    cond = mgr.acquire_conditioner()
    assert cond[0].moves[-1] == ("to_devices", (("cuda:0", "cuda:1"), 25))
    mgr.release_conditioner()
    assert mgr._conditioner is None

    vvae, avae = mgr.acquire_vaes_for_encode(need_audio=True)
    assert vvae.moves[-1] == ("to", "cuda:0") and avae.moves[-1] == ("to", "cuda:0")
    mgr.release_vaes_for_encode()
    assert mgr._video_vae is None and mgr._audio_vae is None

    dit = mgr.acquire_dit("basic", requested_lora="lightx")
    assert dit.moves[-1] == ("to_devices", (("cuda:0", "cuda:1"), 22))
    assert ("dit", ("basic", "lightx")) in loads
    mgr.release_dit()
    assert not mgr._dits

    vvae2, avae2 = mgr.acquire_vaes_for_decode()
    assert vvae2.moves[-1] == ("to", "cuda:0") and avae2.moves[-1] == ("to", "cuda:0")
    mgr.release_vaes()
    assert mgr._video_vae is None and mgr._audio_vae is None

    # 2. Colab L4 (<60 GB RAM): CPU-parks modules without eviction, AND deletes old DiT before loading the other mode!
    l4 = detect_hardware_profile(
        cuda_available=True,
        device_count=1,
        device_props_fn=lambda _: {"major": 8, "minor": 9, "total_memory": int(22.5 * 1024**3)},
        cuda_version="12.4",
        ram_gib=50.0,
    )
    events: list[str] = []

    def load_l4_dit(mode: str):
        # Assert previous mode was ALREADY deleted before loading the new mode on <60 GiB RAM.
        assert len(mgr_l4._dits) == 0
        events.append(f"load:{mode}")
        return _MockSplitModule(mode)

    mgr_l4 = StageSwapManager(
        l4,
        load_conditioner_fn=lambda: (events.append("load:cond") or _MockSplitModule("qwen")),
        load_dit_fn=load_l4_dit,
        load_video_vae_fn=lambda: (events.append("load:vvae") or _MockDeviceModule("vvae")),
        load_audio_vae_fn=lambda: (events.append("load:avae") or _MockDeviceModule("avae")),
    )
    c1 = mgr_l4.acquire_conditioner()
    mgr_l4.release_conditioner()
    assert c1.moves[-1] == ("to", "cpu")
    assert mgr_l4._conditioner is c1

    # Re-acquiring conditioner reuses CPU-resident instance with zero reload.
    mgr_l4.acquire_conditioner()
    assert events.count("load:cond") == 1

    d_basic = mgr_l4.acquire_dit("basic")
    assert mgr_l4._conditioner.moves[-1] == ("to", "cpu")
    mgr_l4.release_dit()
    assert d_basic.moves[-1] == ("to", "cpu")

    # Re-acquiring basic reuses resident instance.
    assert mgr_l4.acquire_dit("basic") is d_basic
    assert events.count("load:basic") == 1

    # Switching to reference evicts basic first so only 1 DiT lives in RAM.
    d_ref = mgr_l4.acquire_dit("reference")
    assert list(mgr_l4._dits.keys()) == ["reference"] and d_ref is not d_basic


def test_stage_swap_manager_a100_40_and_80_g4_residency():
    a40 = detect_hardware_profile(
        cuda_available=True,
        device_count=1,
        device_props_fn=lambda _: {"major": 8, "minor": 0, "total_memory": int(39.5 * 1024**3)},
        cuda_version="12.4",
        ram_gib=83.0,
    )
    mgr40 = StageSwapManager(
        a40,
        load_conditioner_fn=lambda: _MockSplitModule("qwen"),
        load_dit_fn=lambda m: _MockSplitModule(m),
        load_video_vae_fn=lambda: _MockDeviceModule("vvae"),
        load_audio_vae_fn=lambda: _MockDeviceModule("avae"),
    )
    cond40 = mgr40.acquire_conditioner()
    mgr40.release_conditioner()
    assert cond40.moves[-1] == ("to", "cpu")
    dit40 = mgr40.acquire_dit("basic")
    mgr40.release_dit()
    assert dit40.moves[-1][1][0] == ("cuda:0",)  # stays GPU-resident!

    g4 = detect_hardware_profile(
        cuda_available=True,
        device_count=1,
        device_props_fn=lambda _: {"major": 12, "minor": 0, "total_memory": int(95.0 * 1024**3)},
        cuda_version="13.0",
        ram_gib=177.0,
        native_nvfp4_probe=lambda *_: True,
    )
    mgr_g4 = StageSwapManager(
        g4,
        load_conditioner_fn=lambda: _MockSplitModule("qwen"),
        load_dit_fn=lambda m: _MockSplitModule(m),
        load_video_vae_fn=lambda: _MockDeviceModule("vvae"),
        load_audio_vae_fn=lambda: _MockDeviceModule("avae"),
    )
    cond_g4 = mgr_g4.acquire_conditioner()
    mgr_g4.release_conditioner()
    assert cond_g4.moves[-1] != ("to", "cpu")  # stays on GPU!
    mgr_g4.acquire_dit("basic")
    mgr_g4.acquire_dit("reference")
    assert set(mgr_g4._dits) == {"basic", "reference"}  # dual DiTs stay GPU-resident!


def test_ensure_config_snapshot_excludes_all_weight_binaries(monkeypatch):
    calls: list[dict[str, Any]] = []
    fake_hub = SimpleNamespace(snapshot_download=lambda **kw: calls.append(kw) or "/tmp/snap")
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    path_full = ensure_config_snapshot("MiniMaxAI/MiniMax-H3", include_text_encoder=True)
    path_no_txt = ensure_config_snapshot("MiniMaxAI/MiniMax-H3", include_text_encoder=False)
    assert path_full == "/tmp/snap" and path_no_txt == "/tmp/snap"
    assert "*.safetensors" in calls[0]["ignore_patterns"]
    assert "*.bin" in calls[0]["ignore_patterns"]
    assert "text_encoder/*.json" in calls[0]["allow_patterns"]
    assert "text_encoder/*.json" not in calls[1]["allow_patterns"]


def test_h3_compat_zerogpu_share_and_ncii_gating(monkeypatch):
    monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.delenv("H3_DISABLE_SPACES", raising=False)
    monkeypatch.delenv("H3_GRADIO_SHARE", raising=False)
    monkeypatch.delenv("H3_NCII_GUARD", raising=False)

    assert h3_compat.is_zerogpu_runtime() is False

    @h3_compat.gpu_task(duration=60, size="xlarge")
    def sample_fn(x):
        return x + 1

    assert sample_fn(41) == 42

    # When SPACE_ID + SPACES_ZERO_GPU=1 + fake spaces module are active, gpu_task wraps with spaces.GPU.
    wrapped = []
    fake_spaces = SimpleNamespace(
        config=SimpleNamespace(Config=SimpleNamespace(zero_gpu=True)),
        GPU=lambda **kw: (lambda fn: wrapped.append((fn.__name__, kw)) or fn),
    )
    monkeypatch.setitem(sys.modules, "spaces", fake_spaces)
    monkeypatch.setenv("SPACE_ID", "owner/space")
    monkeypatch.setenv("SPACES_ZERO_GPU", "1")
    assert h3_compat.is_zerogpu_runtime() is True

    @h3_compat.gpu_task(duration=90)
    def space_fn():
        return "ok"

    assert wrapped == [("space_fn", {"duration": 90})]

    monkeypatch.setenv("H3_DISABLE_SPACES", "1")
    assert h3_compat.is_zerogpu_runtime() is False

    # Colab/Kaggle share auto-detection & override.
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release")
    assert h3_compat.should_share_gradio() is True
    monkeypatch.setenv("H3_GRADIO_SHARE", "0")
    assert h3_compat.should_share_gradio() is False

    # NCII guard stays off by default AND stays off on non-Linux even if H3_NCII_GUARD=1.
    monkeypatch.setattr(h3_compat.sys, "platform", "win32")
    monkeypatch.setenv("H3_NCII_GUARD", "1")
    assert h3_compat.should_enable_ncii_guard() is False
    monkeypatch.setattr(h3_compat.sys, "platform", "linux")
    assert h3_compat.should_enable_ncii_guard() is True
    monkeypatch.setenv("H3_NCII_GUARD", "0")
    assert h3_compat.should_enable_ncii_guard() is False


def test_colab_kaggle_launcher_prefetch_headless_and_offline_upsample_error(monkeypatch, tmp_path):
    # 1. --prefetch-only configures env and downloads only NVFP4 weights + JSON configs without importing app.
    downloaded: list[str] = []
    monkeypatch.setattr(h3_runtime, "ensure_config_snapshot", lambda repo, include_text_encoder=True: str(tmp_path))

    def fake_resolve(repo, fname):
        downloaded.append(fname)
        p = tmp_path / Path(fname).name
        p.write_bytes(b"ok")
        return str(p)

    monkeypatch.setattr(h3_runtime, "resolve_nvfp4_file", fake_resolve)
    monkeypatch.setattr(
        h3_runtime,
        "detect_hardware_profile",
        lambda req="auto": detect_hardware_profile("cpu", cuda_available=False, ram_gib=29.0),
    )

    rc = launcher.main(["--prefetch-only", "--profile", "kaggle_t4x2", "--conditioner", "local"])
    assert rc == 0
    assert os.environ["H3_PROFILE"] == "kaggle_t4x2"
    assert os.environ["H3_CONDITIONER_MODE"] == "local"
    assert downloaded == [
        "minimax_h3_fl2va_pruned_nvfp4.safetensors",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    ]

    # 2. Headless `--prompt` configures env BEFORE importing/calling `app`, runs generation, copies MP4.
    src_mp4 = tmp_path / "generated.mp4"
    src_mp4.write_bytes(b"mp4bytes")
    seen_calls: list[dict[str, Any]] = []
    fake_app = SimpleNamespace(
        OUTPUT_DIR=str(tmp_path),
        load_models=lambda: seen_calls.append({"loaded": os.environ["H3_PROFILE"]}) or None,
        generate=lambda **kw: seen_calls.append(kw) or (SimpleNamespace(path=str(src_mp4)), "ok report", ""),
        app=SimpleNamespace(launch=lambda **kw: pytest.fail("headless --prompt must not launch Gradio")),
    )
    monkeypatch.setitem(sys.modules, "app", fake_app)
    out_mp4 = tmp_path / "out_video.mp4"
    rc2 = launcher.main(["--profile", "colab_l4", "--prompt", "A neon street", "--output", str(out_mp4), "--lora", "lightx"])
    assert rc2 == 0
    assert out_mp4.read_bytes() == b"mp4bytes"
    assert seen_calls[0] == {"loaded": "colab_l4"}
    assert seen_calls[1]["prompt"] == "A neon street" and seen_calls[1]["lora"] == "lightx"

    # 3. Offline `upsample=True` surfaces actionable guidance when remote conditioner Space is unreachable.
    ns = load_functions(
        "_encode_with_cache",
        _CONDITION_CACHE={},
        _CONDITION_CACHE_LOCK=h3_runtime.threading.RLock(),
        _CONDITION_CACHE_MAX_ENTRIES=4,
        _CONDITION_CACHE_MAX_BYTES=40 * 1024**2,
        CONDITIONER_MODE="local",
        CONDITIONER_SPACE="multimodalart/qwen3vl-conditioner",
        STAGE_MANAGER=object(),
        CANVASES={"960x544 · 16:9 fast": (544, 960)},
        _file_digest=lambda p: "",
        _cache_entry_bytes=lambda *a: 0,
        encode_remote=lambda *a, **kw: (_ for _ in ()).throw(ConnectionError("offline")),
    )
    with pytest.raises(RuntimeError, match="upsample=False"):
        ns["_encode_with_cache"]("hello", None, None, "960x544 · 16:9 fast", 124, upsample=True)


def test_staged_nvfp4_pipeline_lifecycle_and_ref2va_audio_stub(monkeypatch, tmp_path):
    """Exercise `h3_split_blocks.H3NVFP4Pipeline` with lightweight Diffusers module stubs."""
    import types
    from h3_nvfp4 import H3NVFP4Transformer

    class _StubModularPipeline:
        def __init__(self, blocks=None):
            self.blocks = blocks
            self.components = {}

        def update_components(self, **kw):
            self.components.update(kw)
            for k, v in kw.items():
                setattr(self, k, v)

    class _StubSeq:
        pass

    def _mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

    for mod_name, attrs in (
        ("diffusers", {}),
        ("diffusers.modular_pipelines", {}),
        ("diffusers.modular_pipelines.modular_pipeline", {"ModularPipeline": _StubModularPipeline, "SequentialPipelineBlocks": _StubSeq}),
        ("diffusers.modular_pipelines.modular_pipeline_utils", {"OutputParam": object}),
        ("diffusers.modular_pipelines.minimax_h3", {}),
        ("diffusers.modular_pipelines.minimax_h3.modular_pipeline", {"MiniMaxH3ModularPipeline": _StubModularPipeline}),
        ("diffusers.modular_pipelines.minimax_h3.before_encoder", {"MiniMaxH3Ref2VASetupStep": object}),
        ("diffusers.modular_pipelines.minimax_h3.decoders", {"MiniMaxH3AfterDenoiseStep": object}),
        ("diffusers.modular_pipelines.minimax_h3.encoders", {
            "MiniMaxH3Ref2VAReferenceEncoderStep": object,
            "MiniMaxH3Ref2VATextEncoderStep": object,
            "MiniMaxH3TextEncoderStep": object,
        }),
        ("diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3", {
            "MiniMaxH3AutoKeyframeVaeEncoderStep": object,
            "MiniMaxH3AutoResizeStep": object,
            "MiniMaxH3CoreDenoiseStep": object,
            "MiniMaxH3DecodeStep": object,
            "MiniMaxH3Ref2VACoreDenoiseStep": object,
            "_generation_outputs": lambda: [],
        }),
    ):
        monkeypatch.setitem(sys.modules, mod_name, _mod(mod_name, **attrs))

    sys.modules.pop("h3_split_blocks", None)
    import h3_split_blocks

    # 1. Verify _audio_vae_or_config_stub avoids None.config crashes when need_audio=False.
    stub = h3_split_blocks._audio_vae_or_config_stub(None)
    assert len(stub.config.latents_mean) == 32 and len(stub.config.latents_std) == 32
    real_audio_vae = SimpleNamespace(config=SimpleNamespace(latents_mean=[0.0], latents_std=[1.0]))
    assert h3_split_blocks._audio_vae_or_config_stub(real_audio_vae) is real_audio_vae

    # 2. Verify H3StagedModularPipeline.device and _execution_device resolve buffer-only H3NVFP4Transformer.
    tiny_dit = H3NVFP4Transformer(num_layers=1, num_refiner_layers=1, hidden_size=32, num_attention_heads=2, attention_head_dim=16, ffn_dim=48)
    stage_pipe = h3_split_blocks.H3StagedModularPipeline()
    stage_pipe.update_components(transformer=tiny_dit)
    assert stage_pipe.device == torch.device("cpu")
    assert stage_pipe._execution_device == torch.device("cpu")

    # 3. Verify run_staged_generation with evicted Kaggle profile applies requested_lora before set_active.
    from safetensors.torch import save_file
    import h3_lora

    lightx_path = tmp_path / "lightx.safetensors"
    save_file(
        {
            "transformer_blocks.0.attn.to_q.lora_A.default.weight": torch.ones(2, 32) * 0.05,
            "transformer_blocks.0.attn.to_q.lora_B.default.weight": torch.ones(32, 2) * 0.05,
        },
        str(lightx_path),
    )
    monkeypatch.setattr(h3_lora, "LARRY_FILE", "off")
    monkeypatch.setattr(h3_lora, "LARRY_V4_FILE", "off")
    monkeypatch.setattr(h3_lora, "DMAD_FILE", "off")
    monkeypatch.setattr(h3_lora, "LIGHTX_FILE", str(lightx_path))
    monkeypatch.setenv("H3_LIGHTX", "on")

    t4_prof = detect_hardware_profile("cpu", cuda_available=False, ram_gib=29.0)
    mgr = StageSwapManager(
        t4_prof,
        load_dit_fn=lambda m, requested_lora=None: H3NVFP4Transformer(
            num_layers=1, num_refiner_layers=1, hidden_size=32, num_attention_heads=2, attention_head_dim=16, ffn_dim=48
        ),
        load_video_vae_fn=lambda: SimpleNamespace(
            config=SimpleNamespace(latents_mean=[0.0] * 24, latents_std=[1.0] * 24),
            decode=lambda z, return_dict=False: (torch.zeros(1, 3, 2, 16, 16),),
        ),
        load_audio_vae_fn=lambda: SimpleNamespace(
            config=SimpleNamespace(latents_mean=[0.0] * 32, latents_std=[1.0] * 32, sampling_rate=32000),
            decode=lambda a, return_dict=False: (torch.zeros(2, 1, 160),),
        ),
    )

    class _FakeExecPipe:
        def __init__(self):
            self.transformer = None
            self.video_processor = None

        def __call__(self, **kw):
            assert self.transformer._lora_state["active"] == "lightx"
            assert self.transformer._step_cache.active is False
            return {"latents": torch.zeros(1, 24, 2, 2, 2), "audio_latents": torch.zeros(2, 32, 4), "timesteps": [1, 2, 3, 4]}

    out = h3_split_blocks.run_staged_generation(
        _FakeExecPipe(),
        None,
        mgr,
        "basic",
        {"num_inference_steps": 4, "generator": torch.Generator("cpu").manual_seed(1)},
        active_lora="lightx",
    )
    assert out["active_lora"] == "lightx"
    assert out["audio"].shape == (1, 2, 160)
    assert not mgr._dits and mgr._video_vae is None
    sys.modules.pop("h3_split_blocks", None)
