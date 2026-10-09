"""Tiny local safetensors fixtures only: tests never download a real model or adapter."""
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

import h3_custom_lora as custom


class TinyTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_attention_heads=1, attention_head_dim=3)
        self.left = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)


def tensors(prefix="left", peft=True):
    suffix = ".default.weight" if peft else ".weight"
    return {prefix + ".lora_A" + suffix: torch.tensor([[1.0, 2.0, 3.0], [0.5, 0.25, -0.5]]),
            prefix + ".lora_B" + suffix: torch.tensor([[0.1, 0.2], [0.3, 0.4]])}


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    custom._CACHE.clear()
    monkeypatch.setattr(custom.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * 1024**3))
    remote = tmp_path / "remote"
    remote.mkdir()
    path = remote / "adapter.safetensors"
    save_file(tensors(), path)
    downloads, inspections = [], []

    def model_info(repo, *, revision, files_metadata):
        inspections.append((repo, revision, files_metadata))
        return SimpleNamespace(sha="a" * 40, siblings=[SimpleNamespace(rfilename=p.name, size=p.stat().st_size)
                                                     for p in remote.iterdir()])

    def download(repo, filename, *, revision, local_dir):
        downloads.append((repo, filename, revision))
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(remote / filename, target)
        return str(target)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=lambda: SimpleNamespace(model_info=model_info), hf_hub_download=download))
    yield SimpleNamespace(remote=remote, downloads=downloads, inspections=inspections)
    custom._CACHE.clear()


@pytest.mark.parametrize("source,filename,revision", [
    ("owner/repo", "", "main"),
    ("https://huggingface.co/owner/repo", "", "main"),
    ("https://huggingface.co/owner/repo/blob/main/a.safetensors", "a.safetensors", "main"),
    ("https://huggingface.co/owner/repo/resolve/v2/sub/a.safetensors?download=true", "sub/a.safetensors", "v2"),
    ("https://huggingface.co/owner/repo/tree/dev%2Ftest", "", "dev/test"),
])
def test_source_parser(source, filename, revision):
    assert custom.parse_source(source) == {"repo_id": "owner/repo", "revision": revision, "filename": filename}


@pytest.mark.parametrize("source", [
    "https://example.com/owner/repo/a.safetensors", "http://huggingface.co/owner/repo",
    "https://huggingface.co@evil.com/owner/repo", "https://user@huggingface.co/owner/repo",
    "https://huggingface.co/spaces/owner/repo", "https://huggingface.co/datasets/owner/repo",
    "https://huggingface.co/owner/repo/blob/main/../../a.safetensors",
    "https://huggingface.co/owner/repo/blob/main/a.bin", "owner/repo/extra", "../repo",
    "https://huggingface.co/owner/repo/tree/main/subdir",
])
def test_arbitrary_urls_and_unsafe_or_non_tensor_paths_are_rejected(source):
    with pytest.raises(ValueError):
        custom.parse_source(source)


def test_conflicting_link_parameters_are_rejected():
    link = "https://huggingface.co/owner/repo/blob/v2/a.safetensors"
    with pytest.raises(ValueError, match="Revision conflicts"):
        custom.parse_source(link, revision="main")
    with pytest.raises(ValueError, match="Filename conflicts"):
        custom.parse_source(link, filename="other.safetensors")


def test_empty_disabled_and_zero_strength_do_not_access_hub(fake_hub):
    assert custom.prepare_adapters([], None) == []
    model = TinyTransformer()
    assert custom.prepare_adapters('[{"source":"owner/repo","enabled":false}]', model) == []
    assert custom.prepare_adapters([{"source": "owner/repo", "strength": 0}], model) == []
    assert not fake_hub.downloads and not fake_hub.inspections


def test_multiple_repo_files_require_explicit_selection(fake_hub):
    save_file(tensors(), fake_hub.remote / "other.safetensors")
    source = custom.inspect_source("owner/repo")
    assert source["filename"] == ""
    assert source["files"] == ["adapter.safetensors", "other.safetensors"]
    with pytest.raises(ValueError, match="choose a filename"):
        custom.prepare_adapters([{"source": "owner/repo"}], TinyTransformer())
    assert not fake_hub.downloads
    prepared = custom.prepare_adapters([{"source": "owner/repo", "filename": "other.safetensors", "strength": -0.5}], TinyTransformer())
    assert prepared[0]["scale"] == -0.5
    assert fake_hub.downloads == [("owner/repo", "other.safetensors", "a" * 40)]


def test_config_alpha_and_cache_pin_immutable_commit(fake_hub):
    (fake_hub.remote / "adapter_config.json").write_text('{"lora_alpha":8,"r":2}', encoding="utf-8")
    model = TinyTransformer()
    first = custom.prepare_adapters([{"source": "owner/repo", "strength": 0.5}], model)
    second = custom.prepare_adapters([{"source": "owner/repo", "strength": 1.25}], model)
    assert first[0]["target_scales"] == {"left.weight": 4.0}
    assert first[0]["scale"] == 0.5 and second[0]["scale"] == 1.25
    assert first[0]["id"] == second[0]["id"]
    assert len(fake_hub.downloads) == 2  # config + weights, once
    assert all(request[2] == "a" * 40 for request in fake_hub.downloads)


def test_reference_conversion_and_per_module_alpha_are_preserved():
    weights = {"blocks.0.attn.qkv_proj.lora_A.weight": torch.ones(2, 3),
               "blocks.0.attn.qkv_proj.lora_B.weight": torch.arange(18, dtype=torch.float32).reshape(9, 2),
               "blocks.0.attn.qkv_proj.alpha": torch.tensor(8.0)}
    spec = custom.decode_adapter(weights, {"lora_alpha": "2"}, {"lora_alpha": 4}, 3)
    assert len(spec["entries"]) == 3
    assert set(spec["target_scales"].values()) == {4.0}
    assert [key for key, *_ in spec["entries"]] == [f"transformer_blocks.0.attn.to_{kind}.weight" for kind in "qkv"]


def test_prefixes_and_alpha_patterns():
    spec = custom.decode_adapter(tensors("base_model.model.transformer.left"), {},
                                 {"lora_alpha": 4, "alpha_pattern": {"left": 12}}, 3)
    assert spec["target_scales"] == {"left.weight": 6.0}


def test_dmad_native_attention_and_peft_feed_forward_pairs_preserve_row_order():
    # Actual DMAD headers mix dotted down/up attention factors with PEFT A/B feed-forward factors.
    modules = {
        "transformer_blocks.0.attn.to_q": (".lora.down.weight", ".lora.up.weight", 5),
        "transformer_blocks.49.attn.to_out.0": (".lora.down.weight", ".lora.up.weight", 4),
        "token_refiner.refiner_blocks.1.attn.to_v": (".lora.down.weight", ".lora.up.weight", 5),
        "transformer_blocks.0.ff.net.0.proj": (".lora_A.weight", ".lora_B.weight", 8),
        "token_refiner.refiner_blocks.1.ff.net.2": (".lora_A.weight", ".lora_B.weight", 4),
    }
    data = {}
    for module, (down, up, rows) in modules.items():
        data[module + down] = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
        data[module + up] = torch.arange(rows * 2, dtype=torch.bfloat16).reshape(rows, 2)
    spec = custom.decode_adapter(data, {"lora_alpha": "8"}, {}, 5)
    assert len(spec["entries"]) == len(modules)
    assert set(spec["target_scales"].values()) == {4.0}
    for key, a, b in spec["entries"]:
        module = key.removesuffix(".weight")
        down, up, _ = modules[module]
        assert torch.equal(a, data[module + down])
        assert torch.equal(b, data[module + up])  # Native FF gate rows must not be swapped again.


@pytest.mark.parametrize("down,up", [
    (".lora_A.weight", ".lora.up.weight"), (".lora.down.weight", ".lora_B.weight"),
    (".lora_down.weight", ".lora.up.weight"), (".lora.down.weight", ".lora_up.weight"),
    (".lora_A.default.weight", ".lora.up.weight"),
])
def test_dmad_and_other_suffix_families_cannot_supply_each_others_missing_partner(down, up):
    module = "transformer_blocks.0.attn.to_q"
    data = {module + down: torch.ones(2, 3), module + up: torch.ones(5, 2)}
    with pytest.raises(ValueError, match="Mixed LoRA"):
        custom.decode_adapter(data, {}, {}, 5)


@pytest.mark.parametrize("suffix,match", [
    (".lora.down.weight", "Missing LoRA A/B"),
    (".lora.down.default.weight", "Unsupported LoRA tensor"),
])
def test_dmad_missing_and_unknown_pair_suffixes_still_fail(suffix, match):
    with pytest.raises(ValueError, match=match):
        custom.decode_adapter({"transformer_blocks.0.attn.to_q" + suffix: torch.ones(2, 3)}, {}, {}, 5)


def test_dmad_pair_aliases_and_reference_target_collisions_cannot_double_apply():
    a, b = torch.ones(2, 3), torch.ones(5, 2)
    module = "transformer_blocks.0.attn.to_out.0"
    native = {module + ".lora.down.weight": a, module + ".lora.up.weight": b}
    aliases = {**native, **{"transformer." + key: value for key, value in native.items()}}
    with pytest.raises(ValueError, match="Ambiguous LoRA module aliases"):
        custom.decode_adapter(aliases, {}, {}, 5)
    collision = {**native, "blocks.0.attn.out_proj.lora_A.weight": a, "blocks.0.attn.out_proj.lora_B.weight": b}
    with pytest.raises(ValueError, match="same LoRA target"):
        custom.decode_adapter(collision, {}, {}, 5)
    duplicated = {**native, module + ".lora_A.weight": a, module + ".lora_B.weight": b}
    with pytest.raises(ValueError, match="Mixed LoRA"):
        custom.decode_adapter(duplicated, {}, {}, 5)


def test_all_dmad_module_paths_validate_against_a_real_tiny_h3_without_mutating_it(tmp_path):
    pytest.importorskip("diffusers")
    from diffusers import MiniMaxH3Transformer3DModel
    from safetensors.torch import load_file
    from h3_lora import _prepare_sets

    # Both audited native headers have these six modules in all 50 transformer and two refiner blocks.
    # Retain their block counts and rank while shrinking channel sizes, so this exercises every target on CPU.
    model = MiniMaxH3Transformer3DModel(
        num_attention_heads=1, attention_head_dim=8, hidden_size=8, num_layers=50, num_refiner_layers=2,
        ffn_dim=16, in_channels=3, audio_in_channels=4, patch_size=(1, 1, 1), text_dim=4,
        freq_dim=4, time_embed_hidden_dim=8, time_embed_dim=4, rope_freq_dim=1,
    )
    params = dict(model.named_parameters())
    before = {key: value.detach().clone() for key, value in params.items()}
    data, expected_keys = {}, set()
    for container, count in (("transformer_blocks", 50), ("token_refiner.refiner_blocks", 2)):
        for index in range(count):
            for projection in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2"):
                module = f"{container}.{index}.{projection}"
                target = module + ".weight"
                rows, columns = params[target].shape
                down, up = (".lora.down.weight", ".lora.up.weight") if projection.startswith("attn.") else (
                    ".lora_A.weight", ".lora_B.weight")
                data[module + down] = torch.ones(128, columns, dtype=torch.bfloat16)
                data[module + up] = torch.ones(rows, 128, dtype=torch.bfloat16)
                expected_keys.add(target)
    assert len(data) == 624
    path = tmp_path / "dmad-tiny-native.safetensors"
    save_file(data, path, metadata={"lora_alpha": "128", "lora_rank": "128"})
    spec = custom.decode_adapter(load_file(path), {"lora_alpha": "128", "lora_rank": "128"}, {}, 8)
    spec["scale"] = 1.0
    assert _prepare_sets({"dmad": spec}, params) == expected_keys
    assert len(spec["entries"]) == 312 and set(spec["target_scales"].values()) == {1.0}
    assert all(torch.equal(value, before[key]) for key, value in params.items())


@pytest.mark.parametrize("fault,match", [
    ("unknown", "Unsupported LoRA tensor"), ("missing", "Missing LoRA A/B"),
    ("rank", "matrix shapes"), ("nan", "finite floating"), ("dora", "DoRA"),
    ("rslora", "rank-stabilized"), ("saved", "saved modules"), ("alpha", "finite"),
])
def test_unsupported_or_invalid_formats_fail_explicitly(fault, match):
    data, config = tensors(), {}
    if fault == "unknown":
        data["mystery.weight"] = torch.ones(1)
    elif fault == "missing":
        data.pop("left.lora_B.default.weight")
    elif fault == "rank":
        data["left.lora_B.default.weight"] = torch.ones(2, 3)
    elif fault == "nan":
        data["left.lora_A.default.weight"][0, 0] = float("nan")
    elif fault in {"dora", "rslora"}:
        config["use_" + fault] = True
    elif fault == "saved":
        config["modules_to_save"] = ["left"]
    elif fault == "alpha":
        config["lora_alpha"] = float("nan")
    with pytest.raises(ValueError, match=match):
        custom.decode_adapter(data, {}, config, 3)


def test_shape_validation_occurs_before_any_model_mutation(fake_hub):
    model = TinyTransformer()
    before = model.left.weight.clone()
    save_file(tensors("absent"), fake_hub.remote / "adapter.safetensors")
    with pytest.raises(KeyError, match="not found"):
        custom.prepare_adapters([{"source": "owner/repo"}], model)
    assert torch.equal(before, model.left.weight)


def test_download_and_memory_budgets(fake_hub, monkeypatch):
    model = TinyTransformer()
    monkeypatch.setattr(custom, "MAX_FILE_BYTES", 1)
    with pytest.raises(ValueError, match="file size"):
        custom.prepare_adapters([{"source": "owner/repo"}], model)
    assert not fake_hub.downloads
    monkeypatch.setattr(custom, "MAX_FILE_BYTES", 1024**3)
    monkeypatch.setattr(custom, "MAX_STACK_BYTES", 1)
    with pytest.raises(ValueError, match="Combined ordinary"):
        custom.prepare_adapters([{"source": "owner/repo"}], model)
    assert not fake_hub.downloads


def test_count_strength_and_duplicate_validation(fake_hub):
    model = TinyTransformer()
    with pytest.raises(ValueError, match="at most 4"):
        custom.prepare_adapters([{"source": "owner/repo"}] * 5, model)
    for strength in (float("nan"), 3, True):
        with pytest.raises(ValueError, match="finite"):
            custom.prepare_adapters([{"source": "owner/repo", "strength": strength}], model)
    with pytest.raises(ValueError, match="more than once"):
        custom.prepare_adapters([{"source": "owner/repo"}] * 2, model)


def test_cpu_cache_evicts_within_budget(fake_hub, monkeypatch):
    model = TinyTransformer()
    save_file(tensors(), fake_hub.remote / "other.safetensors")
    monkeypatch.setattr(custom, "MAX_CACHE_BYTES", 40)  # one fixture is exactly 40 bytes
    for filename in ("adapter.safetensors", "other.safetensors", "adapter.safetensors"):
        custom.prepare_adapters([{"source": "owner/repo", "filename": filename}], model)
        assert sum(spec["bytes"] for spec in custom._CACHE.values()) <= 40
    assert len(fake_hub.downloads) == 3


def test_insufficient_temporary_disk_space_fails_before_downloading(fake_hub, monkeypatch):
    monkeypatch.setattr(custom.shutil, "disk_usage", lambda path: SimpleNamespace(free=custom.DISK_RESERVE_BYTES))
    with pytest.raises(ValueError, match="Not enough temporary disk space"):
        custom.prepare_adapters([{"source": "owner/repo"}], TinyTransformer())
    assert not fake_hub.downloads


def test_cached_adapter_does_not_require_new_disk_space(fake_hub, monkeypatch):
    model = TinyTransformer()
    custom.prepare_adapters([{"source": "owner/repo"}], model)
    monkeypatch.setattr(custom.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    assert custom.prepare_adapters([{"source": "owner/repo"}], model)
    assert len(fake_hub.downloads) == 1


# Small excerpts read from public safetensors headers with strict HTTP 206 Range requests, not downloaded weights:
# https://huggingface.co/baka999/H3/blob/main/H3_VBVR_Pro_attn_only.safetensors (26,672-byte header, 208 tensors)
# https://huggingface.co/baka999/H3/blob/main/Minimax_H3_Unlocked_V2.safetensors (68,359-byte header, 600 tensors)
# The second file stores one scalar F32 alpha per module; five sampled scalar values were 16.0 (rank is 16).
# https://huggingface.co/baka999/H3/blob/main/NSFW_ANIME_H3_V16-step00002250.safetensors (75,552-byte header, 606 tensors)
# The third file adds audio input/output projections; ten sampled scalar alphas were 16.0 (rank is 16).
OBSERVED_HEADER_EXCERPTS = {
    "H3_VBVR_Pro_attn_only.safetensors": {
        "diffusion_model.blocks.0.attn.out_proj.lora_A.weight": ("BF16", (16, 7168)),
        "diffusion_model.blocks.0.attn.out_proj.lora_B.weight": ("BF16", (5376, 16)),
        "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": ("BF16", (16, 5376)),
        "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": ("BF16", (21504, 16)),
        "diffusion_model.token_refiner.blocks.1.attn.qkv_proj.lora_B.weight": ("BF16", (21504, 16)),
    },
    "Minimax_H3_Unlocked_V2.safetensors": {
        "lora_unet_blocks_0_attn_out_proj.alpha": ("F32", ()),
        "lora_unet_blocks_0_attn_out_proj.lora_down.weight": ("F32", (16, 7168)),
        "lora_unet_blocks_0_attn_out_proj.lora_up.weight": ("F32", (5376, 16)),
        "lora_unet_blocks_0_attn_qkv_proj.lora_up.weight": ("F32", (21504, 16)),
        "lora_unet_blocks_0_mlp_fc1.lora_up.weight": ("F32", (28672, 16)),
        "lora_unet_blocks_0_mlp_fc2.lora_down.weight": ("F32", (16, 14336)),
    },
    "NSFW_ANIME_H3_V16-step00002250.safetensors": {
        "lora_unet_audio_patch_proj.lora_down.weight": ("F32", (16, 32)),
        "lora_unet_audio_patch_proj.lora_up.weight": ("F32", (5376, 16)),
        "lora_unet_audio_patch_proj.alpha": ("F32", ()),
        "lora_unet_final_layer_audio_out.lora_down.weight": ("F32", (16, 5376)),
        "lora_unet_final_layer_audio_out.lora_up.weight": ("F32", (32, 16)),
        "lora_unet_final_layer_audio_out.alpha": ("F32", ()),
    },
}


def kohya_tensors(module, a, b, alpha=None):
    result = {f"{module}.lora_down.weight": a, f"{module}.lora_up.weight": b}
    if alpha is not None:
        result[f"{module}.alpha"] = torch.tensor(float(alpha))
    return result


def test_exact_reported_kohya_key_and_alpha_are_supported():
    # The user's failing key, with small matrix widths but the same rank and alpha as its actual header.
    a, b = torch.arange(48, dtype=torch.float32).reshape(16, 3), torch.ones(4, 16)
    spec = custom.decode_adapter(kohya_tensors("lora_unet_blocks_0_attn_out_proj", a, b, 16), {}, {}, 3)
    assert spec["target_scales"] == {"transformer_blocks.0.attn.to_out.0.weight": 1.0}
    key, actual_a, actual_b = spec["entries"][0]
    assert key == "transformer_blocks.0.attn.to_out.0.weight"
    assert torch.equal(actual_b @ actual_a, b @ a)


@pytest.mark.parametrize("module,expected", [
    ("lora_unet_blocks_49_attn_out_proj", "transformer_blocks.49.attn.to_out.0.weight"),
    ("lora_unet_token_refiner_blocks_1_attn_out_proj", "token_refiner.refiner_blocks.1.attn.to_out.0.weight"),
    ("lora_unet_blocks_0_mlp_fc2", "transformer_blocks.0.ff.net.2.weight"),
    ("lora_unet_blocks_0_adaln_proj_linear", "transformer_blocks.0.adaln_proj.linear.weight"),
    ("lora_unet_final_layer_adaln_proj_linear", "norm_out.linear.weight"),
    ("lora_unet_transformer_blocks_0_attn_to_out_0", "transformer_blocks.0.attn.to_out.0.weight"),
    ("lora_transformer_transformer_blocks_0_attn_to_q", "transformer_blocks.0.attn.to_q.weight"),
    ("lora_unet_token_refiner_refiner_blocks_1_ff_net_2", "token_refiner.refiner_blocks.1.ff.net.2.weight"),
    ("lora_unet_diffusion_model_blocks_0_attn_out_proj", "transformer_blocks.0.attn.to_out.0.weight"),
    ("diffusion_model.blocks.0.attn.out_proj", "transformer_blocks.0.attn.to_out.0.weight"),
])
def test_flattened_and_dotted_h3_module_grammar(module, expected):
    a, b = torch.ones(2, 3), torch.ones(4, 2)
    spec = custom.decode_adapter(kohya_tensors(module, a, b, 8), {}, {}, 3)
    assert spec["entries"][0][0] == expected
    assert spec["target_scales"] == {expected: 4.0}


# These target paths are taken from the pinned official H3 converter, independently of the loader's mapping.
DIRECT_PROJECTIONS = [
    ("video_patch_proj", "proj_in"),
    ("audio_patch_proj", "audio_proj_in"),
    ("condition_proj", "context_embedder"),
    ("time_embedder.proj_in", "time_embedder.linear_1"),
    ("time_embedder.proj_out", "time_embedder.linear_2"),
    ("final_layer.adaln_proj.linear", "norm_out.linear"),
    ("final_layer.video_out", "proj_out"),
    ("final_layer.audio_out", "audio_proj_out"),
]


@pytest.mark.parametrize("reference,target", DIRECT_PROJECTIONS)
@pytest.mark.parametrize("layout", ["flat_reference", "dotted_reference", "flat_diffusers", "peft_diffusers"])
def test_direct_projection_layouts_preserve_factors_and_alpha(reference, target, layout):
    # Non-square matrices with distinct rows expose accidental transposes, QKV splits or SwiGLU swaps.
    a = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 8
    b = torch.arange(10, dtype=torch.float32).reshape(5, 2) / 4
    if layout == "flat_reference":
        data = kohya_tensors("lora_unet_" + reference.replace(".", "_"), a, b, 8)
    elif layout == "dotted_reference":
        module = "diffusion_model." + reference
        data = {module + ".lora_A.weight": a, module + ".lora_B.weight": b, module + ".alpha": torch.tensor(8.0)}
    elif layout == "flat_diffusers":
        data = kohya_tensors("lora_transformer_" + target.replace(".", "_"), a, b, 8)
    else:
        module = "base_model.model.transformer." + target
        data = {module + ".lora_A.default.weight": a, module + ".lora_B.default.weight": b,
                module + ".alpha": torch.tensor(8.0)}
    spec = custom.decode_adapter(data, {"ss_network_alpha": "2"}, {"lora_alpha": 4}, 3)
    assert len(spec["entries"]) == 1
    key, actual_a, actual_b = spec["entries"][0]
    assert key == target + ".weight"
    assert torch.equal(actual_a, a) and torch.equal(actual_b, b)
    assert spec["target_scales"] == {key: 4.0}
    assert torch.equal((actual_b @ actual_a) * spec["target_scales"][key], (b @ a) * 4)


@pytest.mark.parametrize("reference,target", DIRECT_PROJECTIONS)
def test_reference_and_diffusers_projection_aliases_cannot_double_apply(reference, target):
    a, b = torch.ones(2, 3), torch.ones(5, 2)
    data = kohya_tensors("lora_unet_" + reference.replace(".", "_"), a, b)
    data.update(kohya_tensors("lora_unet_" + target.replace(".", "_"), a, b))
    with pytest.raises(ValueError, match="same LoRA target"):
        custom.decode_adapter(data, {}, {}, 3)


@pytest.mark.parametrize("container,target", [
    ("blocks_0", "transformer_blocks.0"),
    ("token_refiner_blocks_1", "token_refiner.refiner_blocks.1"),
])
def test_kohya_qkv_split_and_swiglu_permutation_match_full_delta(container, target):
    a = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 8
    qkv_b = torch.arange(18, dtype=torch.float32).reshape(9, 2)
    spec = custom.decode_adapter(kohya_tensors(f"lora_unet_{container}_attn_qkv_proj", a, qkv_b, 2), {}, {}, 3)
    for (key, actual_a, actual_b), part, expected in zip(spec["entries"], "qkv", (qkv_b @ a).chunk(3)):
        assert key == f"{target}.attn.to_{part}.weight"
        assert torch.equal(actual_b @ actual_a, expected)
    fc1_b = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    spec = custom.decode_adapter(kohya_tensors(f"lora_unet_{container}_mlp_fc1", a, fc1_b), {}, {}, 3)
    key, actual_a, actual_b = spec["entries"][0]
    gate, value = (fc1_b @ a).chunk(2)
    assert key == f"{target}.ff.net.0.proj.weight"
    assert torch.equal(actual_b @ actual_a, torch.cat((value, gate)))


def test_native_diffusers_flat_swiglu_is_not_permuted_again():
    a, b = torch.ones(2, 3), torch.arange(16, dtype=torch.float32).reshape(8, 2)
    spec = custom.decode_adapter(kohya_tensors("lora_unet_transformer_blocks_0_ff_net_0_proj", a, b), {}, {}, 3)
    assert spec["entries"][0][0] == "transformer_blocks.0.ff.net.0.proj.weight"
    assert torch.equal(spec["entries"][0][2], b)


@pytest.mark.parametrize("module", [
    "lora_unet_blocks_0_attn_out_proj_extra", "lora_unet_double_blocks_0_img_attn_proj",
    "lora_unet_blocks_00_attn_out_proj", "lora_unet_token_refiner_blocks_0_adaln_proj_linear",
    "lora_unet_blocks_0_attn_out_projection", "lora_unet_left_right",
    "lora_unet_patch_proj", "lora_unet_text_proj", "lora_unet_audio_patch_proj_extra",
    "lora_unet_final_layer_audio_out_extra",
])
def test_unknown_flattened_modules_are_not_guessed(module):
    with pytest.raises(ValueError, match="Unsupported flattened H3"):
        custom.decode_adapter(kohya_tensors(module, torch.ones(2, 3), torch.ones(4, 2)), {}, {}, 3)


def test_aliases_mixed_pair_formats_and_target_collisions_are_rejected():
    a, b = torch.ones(2, 3), torch.ones(4, 2)
    weights = kohya_tensors("lora_unet_blocks_0_attn_out_proj", a, b)
    weights.update(kohya_tensors("blocks.0.attn.out_proj", a, b))
    with pytest.raises(ValueError, match="Ambiguous LoRA module aliases"):
        custom.decode_adapter(weights, {}, {}, 3)
    mixed = {"blocks.0.attn.out_proj.lora_A.weight": a, "blocks.0.attn.out_proj.lora_up.weight": b}
    with pytest.raises(ValueError, match="Mixed LoRA"):
        custom.decode_adapter(mixed, {}, {}, 3)
    weights = kohya_tensors("lora_unet_blocks_0_attn_out_proj", a, b)
    weights.update(kohya_tensors("lora_unet_transformer_blocks_0_attn_to_out_0", a, b))
    with pytest.raises(ValueError, match="same LoRA target"):
        custom.decode_adapter(weights, {}, {}, 3)


@pytest.mark.parametrize("suffix,rows,match", [("attn_qkv_proj", 8, "three attention"), ("mlp_fc1", 7, "even row")])
def test_kohya_incompatible_reference_rows_are_rejected(suffix, rows, match):
    with pytest.raises(ValueError, match=match):
        custom.decode_adapter(kohya_tensors(f"lora_unet_blocks_0_{suffix}", torch.ones(2, 3), torch.ones(rows, 2)), {}, {}, 3)


@pytest.mark.parametrize("filename", list(OBSERVED_HEADER_EXCERPTS))
def test_observed_user_formats_validate_against_real_tiny_h3(tmp_path, filename):
    pytest.importorskip("diffusers")
    from diffusers import MiniMaxH3Transformer3DModel
    from safetensors.torch import load_file
    from h3_lora import _prepare_sets

    model = MiniMaxH3Transformer3DModel(
        num_attention_heads=2, attention_head_dim=16, hidden_size=32, num_layers=1, num_refiner_layers=1,
        ffn_dim=64, text_dim=16, freq_dim=8, time_embed_hidden_dim=32, time_embed_dim=16, rope_freq_dim=2,
        audio_in_channels=8,
    )
    data = {}
    if filename.startswith("H3_VBVR"):
        for container in ("blocks.0", "token_refiner.blocks.0"):
            for part, outputs in (("out_proj", 32), ("qkv_proj", 96)):
                name = f"diffusion_model.{container}.attn.{part}"
                data[name + ".lora_A.weight"] = torch.ones(16, 32, dtype=torch.bfloat16)
                data[name + ".lora_B.weight"] = torch.ones(outputs, 16, dtype=torch.bfloat16)
    else:
        for module, inputs, outputs in (("attn_out_proj", 32, 32), ("attn_qkv_proj", 32, 96),
                                        ("mlp_fc1", 32, 128), ("mlp_fc2", 64, 32)):
            data.update(kohya_tensors(f"lora_unet_blocks_0_{module}", torch.ones(16, inputs), torch.ones(outputs, 16), 16))
        if filename.startswith("NSFW_ANIME"):
            data.update(kohya_tensors("lora_unet_audio_patch_proj", torch.ones(16, 8), torch.ones(32, 16), 16))
            data.update(kohya_tensors("lora_unet_final_layer_audio_out", torch.ones(16, 32), torch.ones(8, 16), 16))
    path = tmp_path / filename
    save_file(data, path)
    before = {name: tensor.clone() for name, tensor in model.named_parameters()}
    spec = custom.decode_adapter(load_file(path), {}, {}, 32)
    spec["scale"] = 1.0
    _prepare_sets({filename: spec}, dict(model.named_parameters()))
    assert set(spec["target_scales"].values()) == {1.0}
    assert len(spec["entries"]) == (6 if filename.startswith("Minimax_") else 8)
    assert all(torch.equal(tensor, before[name]) for name, tensor in model.named_parameters())
