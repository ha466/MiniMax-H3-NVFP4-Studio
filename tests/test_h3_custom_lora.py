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
