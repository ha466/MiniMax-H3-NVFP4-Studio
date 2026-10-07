from types import SimpleNamespace
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

import h3_aoti
import h3_lora


class TinyTransformer(torch.nn.Module):
    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        self.config = SimpleNamespace(num_attention_heads=1, attention_head_dim=3)
        self.left = torch.nn.Parameter(torch.tensor([[0.1, -0.7, 1.5], [0.01, 2.4, -3.1]], dtype=dtype))
        self.right = torch.nn.Parameter(torch.tensor([[0.3, 0.6, -0.9], [0.04, -0.03, 0.2]], dtype=dtype))


def adapter(label, keys, scale=1.0, rank=1):
    a = torch.arange(1, rank * 3 + 1, dtype=torch.float32).reshape(rank, 3).to(torch.bfloat16) / 8
    b = torch.arange(1, 2 * rank + 1, dtype=torch.float32).reshape(2, rank).to(torch.bfloat16) / 4
    return {"label": label, "display_name": label, "steps": 6, "scale": scale,
            "entries": [(key, a, b) for key in keys]}


@pytest.fixture
def configured(monkeypatch):
    sets = {"v1": adapter("v1", ["left"], 1000.0),
            "v4": adapter("v4", ["right"], 1.0, rank=2),
            "lightx": adapter("lightx", ["left", "right"], 0.0625)}
    monkeypatch.setattr(h3_lora, "LARRY_FILE", "v1")
    monkeypatch.setattr(h3_lora, "LARRY_V4_FILE", "v4")
    monkeypatch.setattr(h3_lora, "DEFAULT_LORA", "larry")
    monkeypatch.setenv("H3_LIGHTX", "on")
    monkeypatch.setattr(h3_lora, "_load_larry", lambda dim, filename, *args: sets[filename])
    monkeypatch.setattr(h3_lora, "_load_lightx", lambda: sets["lightx"])
    return sets


def expected_weights(originals, spec):
    result = {key: value.clone() for key, value in originals.items()}
    for key, a, b in spec.get("entries", []):
        result[key] = (originals[key].float() + spec["scale"] * (b.float() @ a.float())).to(originals[key].dtype)
    return result


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_switches_rebuild_exactly_without_aliasing_or_storage_changes(configured, dtype):
    model = TinyTransformer(dtype)
    originals = {key: value.detach().clone() for key, value in model.named_parameters()}
    original_pointers = {key: value.data_ptr() for key, value in model.named_parameters()}
    h3_lora.apply_lora(model)
    state = model._lora_state
    pointers = {key: value.data_ptr() for key, value in model.named_parameters()}
    for key, base in state["base_weights"].items():
        assert base.data_ptr() == original_pointers[key]
        assert base.data_ptr() != pointers[key]
    # Include different target subsets, repeated no-ops, and updates large enough to destroy low bits if subtracted.
    for name in ["larry_v4", "off", "lightx", "larry", "larry", "off"] * 12:
        assert h3_lora.set_active(model, name) == name
        expected = expected_weights(originals, state["sets"].get(name, {}))
        for key, param in model.named_parameters():
            assert torch.equal(param, expected[key]), (name, key)
            assert param.data_ptr() == pointers[key]
            assert torch.equal(state["base_weights"][key], originals[key])


def test_original_safetensors_mapping_is_retained_and_never_modified(configured, tmp_path):
    path = tmp_path / "base.safetensors"
    model = TinyTransformer()
    pristine = {key: value.detach().clone() for key, value in model.named_parameters()}
    save_file(pristine, path)
    mapped = load_file(path)
    model.left = torch.nn.Parameter(mapped["left"])
    model.right = torch.nn.Parameter(mapped["right"])
    h3_lora.apply_lora(model)
    del mapped
    h3_lora.set_active(model, "larry_v4")
    h3_lora.set_active(model, "off")
    on_disk = load_file(path)
    for key, param in model.named_parameters():
        assert torch.equal(param, pristine[key])
        assert torch.equal(on_disk[key], pristine[key])


def test_initialization_is_idempotent_and_off_can_be_the_default(configured, monkeypatch):
    monkeypatch.setattr(h3_lora, "DEFAULT_LORA", "off")
    model = TinyTransformer()
    originals = {key: value.detach().clone() for key, value in model.named_parameters()}
    status = h3_lora.apply_lora(model)
    h3_lora.set_active(model, "larry_v4")
    state = model._lora_state
    assert h3_lora.apply_lora(model) == status
    assert model._lora_state is state
    h3_lora.set_active(model, "off")
    assert all(torch.equal(param, originals[key]) for key, param in model.named_parameters())


@pytest.mark.parametrize("fault", ["missing", "shape", "duplicate", "nonfinite"])
def test_bad_adapter_fails_before_any_weight_is_changed(configured, fault):
    spec = configured["v4"]
    key, a, b = spec["entries"][0]
    if fault == "missing":
        spec["entries"] = [("absent", a, b)]
    elif fault == "shape":
        spec["entries"] = [(key, a[:, :2], b)]
    elif fault == "duplicate":
        spec["entries"].append(spec["entries"][0])
    else:
        spec["scale"] = float("nan")
    model = TinyTransformer()
    originals = {key: (value.data_ptr(), value.detach().clone()) for key, value in model.named_parameters()}
    with pytest.raises((ValueError, KeyError)):
        h3_lora.apply_lora(model)
    assert not hasattr(model, "_lora_state")
    for key, value in model.named_parameters():
        assert value.data_ptr() == originals[key][0]
        assert torch.equal(value, originals[key][1])


def test_failed_partial_switch_is_rebuilt_on_retry(configured, monkeypatch):
    model = TinyTransformer()
    originals = {key: value.detach().clone() for key, value in model.named_parameters()}
    h3_lora.apply_lora(model)
    writer = h3_lora._write_from_originals
    calls = []
    monkeypatch.setattr(h3_aoti, "invalidate_weights", lambda transformer: calls.append(transformer))

    def fail(state, params, name, targets):
        with torch.no_grad():
            params["right"].fill_(999)
        raise RuntimeError("simulated interrupted copy")

    monkeypatch.setattr(h3_lora, "_write_from_originals", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        h3_lora.set_active(model, "lightx")
    assert not model._lora_state["valid"]
    assert calls == [model]
    monkeypatch.setattr(h3_lora, "_write_from_originals", writer)
    # Retrying the previous active name must still restore the right-hand target damaged by the failed switch.
    h3_lora.set_active(model, "larry")
    expected = expected_weights(originals, model._lora_state["sets"]["larry"])
    assert all(torch.equal(param, expected[key]) for key, param in model.named_parameters())
    assert model._lora_state["valid"]


def test_failed_initial_merge_cannot_be_mistaken_for_success(configured, monkeypatch):
    def fail(*args):
        raise RuntimeError("initial merge interrupted")

    monkeypatch.setattr(h3_lora, "_write_from_originals", fail)
    model = TinyTransformer()
    with pytest.raises(RuntimeError, match="interrupted"):
        h3_lora.apply_lora(model)
    with pytest.raises(RuntimeError, match="did not complete"):
        h3_lora.apply_lora(model)


def test_disabled_adapters_and_unknown_selection_are_explicit(configured, monkeypatch):
    monkeypatch.setattr(h3_lora, "LARRY_FILE", "off")
    monkeypatch.setattr(h3_lora, "LARRY_V4_FILE", "off")
    monkeypatch.setenv("H3_LIGHTX", "off")
    model = TinyTransformer()
    assert h3_lora.apply_lora(model) is None
    assert h3_lora.available() == ["off"]
    assert h3_lora.set_active(model, "off") == "off"
    with pytest.raises(ValueError, match="not loaded"):
        h3_lora.set_active(model, "larry_v4")


def test_larry_reference_layout_conversion():
    b = torch.arange(18).reshape(9, 2)
    targets = h3_lora._larry_targets("blocks.3.attn.qkv_proj", b, 3)
    assert [name for name, _ in targets] == [f"transformer_blocks.3.attn.to_{part}.weight" for part in "qkv"]
    assert all(torch.equal(value, b[i * 3:(i + 1) * 3]) for i, (_, value) in enumerate(targets))
    name, value = h3_lora._larry_targets("blocks.2.mlp.fc1", b[:8], 3)[0]
    assert name == "transformer_blocks.2.ff.net.0.proj.weight"
    assert torch.equal(value, torch.cat([b[4:8], b[:4]]))
    assert h3_lora._larry_targets("final_layer.adaln_proj.linear", b, 3)[0][0] == "norm_out.linear.weight"


def test_v4_loader_reads_reference_format_and_selected_file(monkeypatch, tmp_path):
    path = tmp_path / "v4.safetensors"
    a = torch.ones(2, 3, dtype=torch.bfloat16)
    b = torch.arange(18, dtype=torch.bfloat16).reshape(9, 2)
    save_file({"blocks.0.attn.qkv_proj.lora_A.weight": a, "blocks.0.attn.qkv_proj.lora_B.weight": b}, path)
    requests = []

    def download(repo, filename):
        requests.append((repo, filename))
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    filename = "minimax_h3_turbo_v4_step600_ema.safetensors"
    spec = h3_lora._load_larry(3, filename, 0.75, "Larry v4")
    assert requests == [(h3_lora.LARRY_REPO, filename)]
    assert spec["scale"] == 0.75 and spec["steps"] == 6 and spec["display_name"] == "Larry v4"
    assert len(spec["entries"]) == 3
    for i, (key, got_a, got_b) in enumerate(spec["entries"]):
        assert key == f"transformer_blocks.0.attn.to_{'qkv'[i]}.weight"
        assert torch.equal(got_a, a)
        assert torch.equal(got_b, b[i * 3:(i + 1) * 3])


def test_chunked_merge_and_dtype_change_rejection(configured, monkeypatch):
    monkeypatch.setattr(h3_lora, "_ROWS_PER_CHUNK", 1)
    model = TinyTransformer()
    originals = {key: value.detach().clone() for key, value in model.named_parameters()}
    h3_lora.apply_lora(model)
    h3_lora.set_active(model, "larry_v4")
    expected = expected_weights(originals, model._lora_state["sets"]["larry_v4"])
    assert all(torch.equal(param, expected[key]) for key, param in model.named_parameters())
    model.to(dtype=torch.float32)
    with pytest.raises(ValueError, match="dtype"):
        h3_lora.set_active(model, "off")


def test_switch_allowance_uses_measured_work_and_has_an_explicit_override(monkeypatch):
    monkeypatch.delenv("H3_LORA_SWITCH_SECONDS", raising=False)
    model = SimpleNamespace(_lora_state={"sets": {"larry": {}}, "merge_seconds": 100, "base_bytes": 66e9})
    assert h3_lora.switch_time_allowance(model) == 198
    model._lora_state["merge_seconds"] = None
    assert h3_lora.switch_time_allowance(model) == 120
    monkeypatch.setenv("H3_LORA_SWITCH_SECONDS", "45.5")
    assert h3_lora.switch_time_allowance(model) == 46
    for value in ("nan", "inf", "-1"):
        monkeypatch.setenv("H3_LORA_SWITCH_SECONDS", value)
        with pytest.raises(ValueError, match="finite non-negative"):
            h3_lora.switch_time_allowance(model)
    assert h3_lora.switch_time_allowance(None) == 0
