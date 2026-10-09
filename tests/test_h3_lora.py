from types import SimpleNamespace
from contextlib import contextmanager
import runpy
import weakref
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
            "lightx": adapter("lightx", ["left", "right"], 0.0625),
            "dmad": {**adapter("dmad", ["left", "right"], 0.875, rank=2), "steps": 4, "sampler": "dmad"}}
    monkeypatch.setattr(h3_lora, "LARRY_FILE", "v1")
    monkeypatch.setattr(h3_lora, "LARRY_V4_FILE", "v4")
    monkeypatch.setattr(h3_lora, "DMAD_FILE", "mock_dmad.safetensors")
    monkeypatch.setattr(h3_lora, "DEFAULT_LORA", "larry")
    monkeypatch.setenv("H3_LIGHTX", "on")
    monkeypatch.setattr(h3_lora, "_load_larry", lambda dim, filename, *args: sets[filename])
    monkeypatch.setattr(h3_lora, "_load_lightx", lambda: sets["lightx"])
    monkeypatch.setattr(h3_lora, "_load_dmad", lambda dim: sets["dmad"])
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
    for name in ["larry_v4", "dmad", "off", "lightx", "dmad", "larry", "larry", "off"] * 12:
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
    monkeypatch.setattr(h3_lora, "DMAD_FILE", "off")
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


@pytest.fixture
def dmad_file(monkeypatch, tmp_path):
    """Small native DMAD file with the exact mixed suffix families observed in both released headers."""
    path = tmp_path / "dmad.safetensors"
    rank = 128
    data = {}
    for module, columns, rows, down, up in [
        ("transformer_blocks.0.attn.to_q", 3, 5, ".lora.down.weight", ".lora.up.weight"),
        ("transformer_blocks.0.ff.net.0.proj", 3, 8, ".lora_A.weight", ".lora_B.weight"),
        ("token_refiner.refiner_blocks.1.ff.net.2", 4, 3, ".lora_A.weight", ".lora_B.weight"),
    ]:
        data[module + down] = torch.arange(rank * columns, dtype=torch.bfloat16).reshape(rank, columns) / 128
        data[module + up] = torch.arange(rows * rank, dtype=torch.bfloat16).reshape(rows, rank) / 128
    metadata = {"lora_rank": "128", "lora_alpha": "128", "lora_scale": "1.0"}
    save_file(data, path, metadata=metadata)
    requests = []

    def download(repo, filename, *, revision):
        requests.append((repo, filename, revision))
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    monkeypatch.setattr(h3_lora, "DMAD_REPO", "ZhengmingYu/DMAD")
    monkeypatch.setattr(h3_lora, "DMAD_FILE", "minimax_h3/dmad_minimax_h3_4step_full_critic.safetensors")
    monkeypatch.setattr(h3_lora, "DMAD_REVISION", "bcfb2f971bc2c999418c678707e70505a9ec88da")
    monkeypatch.setattr(h3_lora, "DMAD_STRENGTH", 0.75)
    return SimpleNamespace(path=path, data=data, metadata=metadata, requests=requests)


@pytest.mark.parametrize("variant,label", [("full_critic", "Full Critic"), ("lora_critic", "Paper EMA")])
def test_dmad_loader_pins_one_file_and_preserves_native_factors(dmad_file, monkeypatch, variant, label):
    filename = f"minimax_h3/dmad_minimax_h3_4step_{variant}.safetensors"
    monkeypatch.setattr(h3_lora, "DMAD_FILE", filename)
    spec = h3_lora._load_dmad(5)
    assert dmad_file.requests == [("ZhengmingYu/DMAD", filename, h3_lora.DMAD_REVISION)]
    assert spec["display_name"] == f"DMAD {label} (4-step)"
    assert spec["steps"] == 4 and spec["sampler"] == "dmad" and spec["scale"] == 0.75
    assert set(spec["target_scales"].values()) == {1.0}
    assert len(spec["entries"]) == 3
    for key, a, b in spec["entries"]:
        module = key.removesuffix(".weight")
        down, up = (".lora.down.weight", ".lora.up.weight") if ".attn." in module else (
            ".lora_A.weight", ".lora_B.weight")
        assert a.device.type == b.device.type == "cpu"
        assert a.dtype == b.dtype == torch.bfloat16
        assert torch.equal(a, dmad_file.data[module + down])
        assert torch.equal(b, dmad_file.data[module + up])


@pytest.mark.parametrize("description", ["1.0", "0.25", "unused description"])
def test_dmad_loader_applies_alpha_over_rank_once(dmad_file, description):
    metadata = {**dmad_file.metadata, "lora_alpha": "64", "lora_scale": description}
    save_file(dmad_file.data, dmad_file.path, metadata=metadata)
    spec = h3_lora._load_dmad(5)
    assert spec["scale"] == 0.75
    assert set(spec["target_scales"].values()) == {0.5}


@pytest.mark.parametrize("key,value,match", [
    ("lora_rank", "64", "metadata rank"), ("lora_rank", "nan", "metadata rank"),
    ("lora_rank", "garbage", "finite numbers"), ("lora_alpha", "nan", "finite"),
    ("lora_alpha", "0", "positive"), ("lora_alpha", "-1", "positive"),
])
def test_dmad_loader_rejects_inconsistent_rank_and_alpha(dmad_file, key, value, match):
    metadata = {**dmad_file.metadata, key: value}
    save_file(dmad_file.data, dmad_file.path, metadata=metadata)
    with pytest.raises(ValueError, match=match):
        h3_lora._load_dmad(5)


def test_dmad_loader_rejects_mixed_tensor_ranks(dmad_file):
    data = dict(dmad_file.data)
    for key in data:
        if ".attn." in key:
            data[key] = data[key][:64].contiguous() if ".down." in key else data[key][:, :64].contiguous()
    save_file(data, dmad_file.path, metadata=dmad_file.metadata)
    with pytest.raises(ValueError, match="one LoRA rank"):
        h3_lora._load_dmad(5)


def test_dmad_nonfinite_strength_fails_before_download(dmad_file, monkeypatch):
    monkeypatch.setattr(h3_lora, "DMAD_STRENGTH", float("nan"))
    with pytest.raises(ValueError, match="strength must be finite"):
        h3_lora._load_dmad(5)
    assert not dmad_file.requests


@pytest.mark.parametrize("filename", ["off", "OFF", "none", ""])
def test_dmad_can_be_disabled_without_loading_or_changing_startup(configured, monkeypatch, filename):
    monkeypatch.setattr(h3_lora, "DMAD_FILE", filename)
    monkeypatch.setattr(h3_lora, "DEFAULT_LORA", "larry_v4")

    def unexpected_load(*args):
        pytest.fail("disabled DMAD must not download a checkpoint")

    monkeypatch.setattr(h3_lora, "_load_dmad", unexpected_load)
    model = TinyTransformer()
    h3_lora.apply_lora(model)
    assert "dmad" not in model._lora_state["sets"]
    assert model._lora_state["active"] == "larry_v4"


def test_dmad_is_one_turbo_choice_and_can_be_selected_at_startup(configured, monkeypatch):
    monkeypatch.setattr(h3_lora, "DEFAULT_LORA", "dmad")
    model = TinyTransformer()
    h3_lora.apply_lora(model)
    assert h3_lora.available() == ["dmad", "larry", "larry_v4", "lightx", "off"]
    assert model._lora_state["active"] == "dmad"
    assert model._lora_state["sets"]["dmad"]["sampler"] == "dmad"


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


def test_switch_allowance_covers_an_ordinary_only_stack(monkeypatch):
    monkeypatch.delenv("H3_LORA_SWITCH_SECONDS", raising=False)
    model = SimpleNamespace(_lora_state={"sets": {}, "merge_seconds": None, "base_bytes": 0, "custom": []})
    assert h3_lora.switch_time_allowance(model) == 0
    assert h3_lora.switch_time_allowance(model, [{}, {}]) == 360
    model._lora_state["custom"] = [{}]
    assert h3_lora.switch_time_allowance(model, []) == 240
    assert h3_lora.switch_time_allowance(SimpleNamespace(), [{}]) == 240


@pytest.fixture
def large_merge_metadata():
    """60 GiB of model shapes and realistic rank-128 factors, with zero allocated model storage."""
    weight = torch.empty((12288, 8192), device="meta", dtype=torch.bfloat16)
    a = torch.empty((128, 8192), device="meta", dtype=torch.bfloat16)
    b = torch.empty((12288, 128), device="meta", dtype=torch.bfloat16)
    params = {f"layer.{index}.weight": weight for index in range(320)}
    spec = {"scale": 1.0, "entries": [(key, a, b) for key in params]}
    state = {"sets": {"larry_v4": spec}, "active": "larry_v4", "custom": [],
             "merge_seconds": 350.0, "base_bytes": sum(p.numel() * p.element_size() for p in params.values())}
    return SimpleNamespace(_lora_state=state, named_parameters=lambda: iter(params.items())), spec, params


def test_cuda_allowance_is_independent_of_cpu_startup_and_accounts_for_custom_work(large_merge_metadata, monkeypatch):
    monkeypatch.delenv("H3_LORA_SWITCH_SECONDS", raising=False)
    model, spec, _ = large_merge_metadata
    baseline = h3_lora.switch_time_allowance(model, [], merge_device="cuda")
    one = h3_lora.switch_time_allowance(model, [spec], merge_device="cuda")
    two = h3_lora.switch_time_allowance(model, [spec, spec], merge_device="cuda")
    assert 140 <= baseline < one < two <= 260
    assert h3_lora.switch_time_allowance(model, [spec, spec], merge_device="cpu") > 1600
    model._lora_state["merge_seconds"] = 100000
    assert h3_lora.switch_time_allowance(model, [spec, spec], merge_device="cuda") == two
    model._lora_state["merge_seconds"] = None
    assert h3_lora.switch_time_allowance(model, [], merge_device="cuda") == baseline


def test_cuda_allowance_uses_actual_rank_and_sizes_without_a_hard_cap(large_merge_metadata, monkeypatch):
    monkeypatch.delenv("H3_LORA_SWITCH_SECONDS", raising=False)
    model, spec, _ = large_merge_metadata
    smaller = {"scale": 1.0, "entries": [(key, a[:32], b[:, :32]) for key, a, b in spec["entries"]]}
    assert h3_lora.switch_time_allowance(model, [smaller], merge_device="cuda") < h3_lora.switch_time_allowance(
        model, [spec], merge_device="cuda")
    # Do not conceal genuinely large requests behind a fixed 180-second ceiling.
    model._lora_state["base_bytes"] = 2e12
    assert h3_lora.switch_time_allowance(model, [], merge_device="cuda") > 1800


def test_cuda_allowance_covers_unknown_worker_targets_when_clearing_stack(large_merge_metadata, monkeypatch):
    monkeypatch.delenv("H3_LORA_SWITCH_SECONDS", raising=False)
    model, _, _ = large_merge_metadata
    model._lora_state.update(sets={}, custom=[], base_bytes=0)
    # A reused worker can still need to restore a previous custom stack, unknown to this parent state.
    assert h3_lora.switch_time_allowance(model, [], merge_device="cuda") > 90
    assert h3_lora.switch_time_allowance(model, [], merge_device="cpu") == 0


def test_cuda_allowance_device_inference_and_override(large_merge_metadata, monkeypatch):
    monkeypatch.delenv("H3_LORA_SWITCH_SECONDS", raising=False)
    model, spec, params = large_merge_metadata
    expected = h3_lora.switch_time_allowance(model, [spec], merge_device="cuda")
    cuda_params = {key: SimpleNamespace(ndim=2, device=torch.device("cuda"), is_floating_point=lambda: True,
                                      numel=p.numel, element_size=p.element_size) for key, p in params.items()}
    model.named_parameters = lambda: iter(cuda_params.items())
    assert h3_lora.switch_time_allowance(model, [spec]) == expected
    for value, result in [("0", 0), ("45.5", 46)]:
        monkeypatch.setenv("H3_LORA_SWITCH_SECONDS", value)
        assert h3_lora.switch_time_allowance(model, [spec], merge_device="cuda") == result
        assert h3_lora.switch_time_allowance(model, [spec], merge_device="cpu") == result
    for invalid in ("nan", "inf", "-1"):
        monkeypatch.setenv("H3_LORA_SWITCH_SECONDS", invalid)
        with pytest.raises(ValueError, match="finite non-negative"):
            h3_lora.switch_time_allowance(model, [spec], merge_device="cuda")


def test_multiple_ordinary_loras_compose_once_with_turbo_and_survive_turbo_off(configured):
    model = TinyTransformer()
    pristine = {key: p.clone() for key, p in model.named_parameters()}
    h3_lora.apply_lora(model)
    ordinary = [adapter("style", ["left"], 0.7), adapter("character", ["left", "right"], -0.4)]
    ordinary[0]["target_scales"] = {"left": 0.25}
    for turbo in ("lightx", "dmad", "off", "larry_v4", "dmad", "off") * 5:
        h3_lora.set_active(model, turbo, custom_adapters=ordinary)
        active = ([model._lora_state["sets"][turbo]] if turbo != "off" else []) + ordinary
        expected = {key: p.float().clone() for key, p in pristine.items()}
        for spec in active:
            for key, a, b in spec["entries"]:
                expected[key] += (b.float() @ a.float()) * spec["scale"] * spec.get("target_scales", {}).get(key, 1)
        for key, p in model.named_parameters():
            assert torch.equal(p, expected[key].to(p.dtype))
    # A Turbo-only switch preserves the current ordinary adapters.
    before = {key: p.clone() for key, p in model.named_parameters()}
    h3_lora.set_active(model, "off")
    assert all(torch.equal(p, before[key]) for key, p in model.named_parameters())
    # Explicit [] removes the ordinary stack and restores every base bit.
    h3_lora.set_active(model, "off", custom_adapters=[])
    assert all(torch.equal(p, pristine[key]) for key, p in model.named_parameters())


def test_ordinary_adapter_captures_new_targets_and_invalidates_aoti(configured, monkeypatch):
    model = TinyTransformer()
    model.extra = torch.nn.Parameter(torch.full_like(model.left, 0.17))
    pristine = {key: p.clone() for key, p in model.named_parameters()}
    h3_lora.apply_lora(model)
    assert "extra" not in model._lora_state["base_weights"]
    calls = []
    monkeypatch.setattr(h3_aoti, "invalidate_weights", lambda transformer: calls.append(transformer))
    h3_lora.set_active(model, "off", custom_adapters=[adapter("extra", ["extra"])])
    assert calls == [model]
    assert torch.equal(model._lora_state["base_weights"]["extra"], pristine["extra"])
    pointer = model.extra.data_ptr()
    h3_lora.set_active(model, "off", custom_adapters=[])
    assert all(torch.equal(p, pristine[key]) for key, p in model.named_parameters())
    assert model.extra.data_ptr() == pointer


def test_fp32_audio_targets_added_after_bf16_turbo_restore_exactly(monkeypatch):
    pytest.importorskip("diffusers")
    from diffusers import MiniMaxH3Transformer3DModel

    model = MiniMaxH3Transformer3DModel(
        num_attention_heads=1, attention_head_dim=8, hidden_size=8, num_layers=1, num_refiner_layers=1,
        ffn_dim=16, in_channels=3, audio_in_channels=4, patch_size=(1, 1, 1), text_dim=4,
        freq_dim=4, time_embed_hidden_dim=8, time_embed_dim=4, rope_freq_dim=1,
    ).to(dtype=torch.bfloat16)
    # Match the checkpoint's mixed precision without loading any checkpoint or reserving a GPU.
    for name in ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out", "rope"):
        getattr(model, name).float()
    params = dict(model.named_parameters())
    pristine = {key: param.detach().clone() for key, param in params.items()}
    audio_keys = ("audio_proj_in.weight", "audio_proj_out.weight")
    turbo_key = "transformer_blocks.0.attn.to_out.0.weight"
    original_audio_pointers = {key: params[key].data_ptr() for key in audio_keys}

    def make_spec(label, keys, scale):
        entries = []
        for key in keys:
            rows, columns = params[key].shape
            a = torch.arange(1, 2 * columns + 1, dtype=torch.float32).reshape(2, columns) / 8
            b = torch.arange(1, rows * 2 + 1, dtype=torch.float32).reshape(rows, 2) / 16
            entries.append((key, a.to(params[key].dtype), b.to(params[key].dtype)))
        return {"id": label, "label": label, "display_name": label, "steps": 6,
                "scale": scale, "entries": entries}

    turbo_sets = {"v1": make_spec("v1", [turbo_key], 1000.0),
                  "v4": make_spec("v4", [turbo_key], 0.5),
                  "dmad": make_spec("dmad", [turbo_key], 0.875)}
    monkeypatch.setattr(h3_lora, "LARRY_FILE", "v1")
    monkeypatch.setattr(h3_lora, "LARRY_V4_FILE", "v4")
    monkeypatch.setattr(h3_lora, "DMAD_FILE", "mock_dmad.safetensors")
    monkeypatch.setattr(h3_lora, "DEFAULT_LORA", "larry_v4")
    monkeypatch.setenv("H3_LIGHTX", "off")
    monkeypatch.setattr(h3_lora, "_load_larry", lambda dim, filename, *args: turbo_sets[filename])
    monkeypatch.setattr(h3_lora, "_load_dmad", lambda dim: turbo_sets["dmad"])
    h3_lora.apply_lora(model)
    state = model._lora_state
    assert state["active"] == "larry_v4" and params[turbo_key].dtype == torch.bfloat16
    assert not torch.equal(params[turbo_key], pristine[turbo_key])
    assert not set(audio_keys) & state["base_weights"].keys()
    assert all(params[key].dtype == torch.float32 and torch.equal(params[key], pristine[key]) for key in audio_keys)

    # Ordinary adapters can overlap Turbo targets as well as introduce both FP32 audio projections.
    ordinary = make_spec("audio-and-block", [*audio_keys, turbo_key], 1.0)
    ordinary["target_scales"] = {audio_keys[0]: 0.5, audio_keys[1]: 2.0, turbo_key: 0.25}
    pointers = None
    sequence = [("larry_v4", 0.5), ("dmad", 0.75), ("larry", -0.25), ("off", 1.0), ("dmad", 1.0),
                ("larry", None), ("larry_v4", 0.5), ("off", None)]
    for turbo, strength in sequence * 3:
        stack = [] if strength is None else [{**ordinary, "scale": strength}]
        # Simulate a binding left by a previous compiled forward; exercise the real invalidation function.
        for block in model.transformer_blocks:
            block._h3_aoti_binding = {"weights": {"stale": object()}}
        h3_lora.set_active(model, turbo, custom_adapters=stack)
        assert all(block._h3_aoti_binding == {} for block in model.transformer_blocks)
        if pointers is None:
            pointers = {key: param.data_ptr() for key, param in params.items()}
            for key in audio_keys:
                assert state["base_weights"][key].data_ptr() == original_audio_pointers[key]
                assert params[key].data_ptr() != original_audio_pointers[key]
        active = ([state["sets"][turbo]] if turbo != "off" else []) + stack
        expected = {key: value.float().clone() for key, value in pristine.items()}
        for spec in active:
            for key, a, b in spec["entries"]:
                scale = spec["scale"] * spec.get("target_scales", {}).get(key, 1.0)
                expected[key] = expected[key] + (b.float() @ a.float()) * scale
        for key, param in params.items():
            assert param.dtype == pristine[key].dtype
            assert torch.equal(param, expected[key].to(param.dtype)), (turbo, strength, key)
            assert param.data_ptr() == pointers[key]
        assert all(torch.equal(base, pristine[key]) for key, base in state["base_weights"].items())
    assert state["active"] == "off" and state["custom"] == []
    assert all(torch.equal(param, pristine[key]) for key, param in params.items())


def test_ordinary_adapter_works_when_every_turbo_is_disabled(configured, monkeypatch):
    monkeypatch.setattr(h3_lora, "LARRY_FILE", "off")
    monkeypatch.setattr(h3_lora, "LARRY_V4_FILE", "off")
    monkeypatch.setattr(h3_lora, "DMAD_FILE", "off")
    monkeypatch.setenv("H3_LIGHTX", "off")
    model = TinyTransformer()
    pristine = {key: p.clone() for key, p in model.named_parameters()}
    assert h3_lora.apply_lora(model) is None
    h3_lora.set_active(model, "off", custom_adapters=[adapter("custom", ["left"])])
    assert not torch.equal(model.left, pristine["left"])
    h3_lora.set_active(model, "off", custom_adapters=[])
    assert all(torch.equal(p, pristine[key]) for key, p in model.named_parameters())


def test_ordinary_adapter_can_initialize_without_any_turbo_state():
    model = TinyTransformer()
    pristine = {key: p.clone() for key, p in model.named_parameters()}
    h3_lora.set_active(model, "off", custom_adapters=[adapter("custom", ["left"])])
    assert not torch.equal(model.left, pristine["left"])
    assert h3_lora.available() == ["off"]
    h3_lora.set_active(model, "off", custom_adapters=[])
    assert all(torch.equal(p, pristine[key]) for key, p in model.named_parameters())


def test_overflow_does_not_leave_a_valid_adapter_state(configured):
    model = TinyTransformer()
    h3_lora.apply_lora(model)
    broken = adapter("overflow", ["left"], 1e38)
    broken["entries"] = [("left", torch.full((1, 3), 1e30), torch.full((2, 1), 1e30))]
    with pytest.raises(ValueError, match="overflow"):
        h3_lora.set_active(model, "off", custom_adapters=[broken])
    assert not model._lora_state["valid"]
    h3_lora.set_active(model, "off", custom_adapters=[])
    assert model._lora_state["valid"] and torch.isfinite(model.left).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_merge_rejects_both_infinity_signs_and_nan_without_mutating_base(configured, dtype, bad_value):
    model = TinyTransformer(dtype)
    pristine = {key: param.detach().clone() for key, param in model.named_parameters()}
    h3_lora.apply_lora(model)
    broken = adapter("nonfinite", ["left"])
    _, a, b = broken["entries"][0]
    # Leave other columns finite: checking only the maximum would incorrectly accept -Inf here.
    a[0, 0] = bad_value
    with pytest.raises(ValueError, match="overflow"):
        h3_lora.set_active(model, "off", custom_adapters=[broken])
    assert not model._lora_state["valid"]
    for key, original in model._lora_state["base_weights"].items():
        assert torch.equal(original, pristine[key])
    h3_lora.set_active(model, "off", custom_adapters=[])
    assert model._lora_state["valid"]
    assert all(torch.equal(param, pristine[key]) for key, param in model.named_parameters())


def test_merge_reports_start_periodic_progress_and_completion(configured, monkeypatch, capsys):
    model = TinyTransformer()
    h3_lora.apply_lora(model)
    capsys.readouterr()
    times = iter([0, 61, 70, 71])
    monkeypatch.setattr(h3_lora.time, "perf_counter", lambda: next(times))
    h3_lora.set_active(model, "lightx")
    output = capsys.readouterr().out
    assert "merge started: Turbo `lightx`" in output
    assert "merge progress: 1/2 target weights in 61s" in output
    assert output.count("merge progress:") == 1
    assert "merge completed: 2/2 target weights in 71.0s" in output


def test_failed_merge_reports_interrupted_progress(configured, capsys):
    model = TinyTransformer()
    h3_lora.apply_lora(model)
    capsys.readouterr()
    model.to(dtype=torch.float32)
    with pytest.raises(ValueError, match="dtype"):
        h3_lora.set_active(model, "off")
    output = capsys.readouterr().out
    assert "merge started:" in output and "merge interrupted: 0/1 target weights" in output


def test_bad_ordinary_stack_does_not_modify_current_stack_or_weights(configured):
    model = TinyTransformer()
    h3_lora.apply_lora(model)
    good = adapter("good", ["right"])
    h3_lora.set_active(model, "larry", custom_adapters=[good])
    snapshot = {key: p.clone() for key, p in model.named_parameters()}
    with pytest.raises(KeyError):
        h3_lora.set_active(model, "off", custom_adapters=[good, adapter("bad", ["missing"])])
    assert model._lora_state["active"] == "larry" and model._lora_state["custom"] == [good]
    assert all(torch.equal(p, snapshot[key]) for key, p in model.named_parameters())


def test_failed_ordinary_merge_restores_previous_stack_on_retry(configured, monkeypatch):
    model = TinyTransformer()
    h3_lora.apply_lora(model)
    good = adapter("good", ["right"])
    h3_lora.set_active(model, "larry", custom_adapters=[good])
    snapshot = {key: p.clone() for key, p in model.named_parameters()}
    writer = h3_lora._write_from_originals

    def fail(state, params, name, targets):
        with torch.no_grad():
            params["left"].fill_(777)
        raise RuntimeError("interrupted ordinary merge")

    monkeypatch.setattr(h3_lora, "_write_from_originals", fail)
    with pytest.raises(RuntimeError, match="interrupted ordinary"):
        h3_lora.set_active(model, "off", custom_adapters=[adapter("replacement", ["left"])])
    assert not model._lora_state["valid"] and "pending_custom" not in model._lora_state
    assert model._lora_state["custom"] == [good]
    monkeypatch.setattr(h3_lora, "_write_from_originals", writer)
    h3_lora.set_active(model, "larry")
    assert model._lora_state["valid"]
    assert all(torch.equal(p, snapshot[key]) for key, p in model.named_parameters())


def test_default_is_larry_v4_and_explicit_environment_setting_still_wins(monkeypatch):
    monkeypatch.delenv("H3_LORA_DEFAULT", raising=False)
    assert runpy.run_path(h3_lora.__file__)["DEFAULT_LORA"] == "larry_v4"
    for choice in ("larry", "off"):
        monkeypatch.setenv("H3_LORA_DEFAULT", choice)
        assert runpy.run_path(h3_lora.__file__)["DEFAULT_LORA"] == choice


def test_dmad_environment_defaults_and_overrides(monkeypatch):
    defaults = {
        "DMAD_REPO": "ZhengmingYu/DMAD",
        "DMAD_FILE": "minimax_h3/dmad_minimax_h3_4step_full_critic.safetensors",
        "DMAD_REVISION": "bcfb2f971bc2c999418c678707e70505a9ec88da",
        "DMAD_STRENGTH": 1.0,
    }
    for name in defaults:
        monkeypatch.delenv("H3_" + name, raising=False)
    settings = runpy.run_path(h3_lora.__file__)
    assert {name: settings[name] for name in defaults} == defaults
    overrides = {"DMAD_REPO": "owner/DMAD", "DMAD_FILE": "paper.safetensors",
                 "DMAD_REVISION": "a" * 40, "DMAD_STRENGTH": 0.8}
    for name, value in overrides.items():
        monkeypatch.setenv("H3_" + name, str(value))
    settings = runpy.run_path(h3_lora.__file__)
    assert {name: settings[name] for name in overrides} == overrides


@pytest.mark.parametrize("fail", [False, True])
def test_cuda_merge_precision_and_autocast_are_restored_even_on_failure(monkeypatch, fail):
    calls = []

    @contextmanager
    def autocast(*, device_type, enabled):
        calls.append((device_type, enabled))
        yield
        calls.append("exited")

    monkeypatch.setattr(torch, "autocast", autocast)
    backend = torch.backends.cuda.matmul
    previous = backend.fp32_precision
    try:
        backend.fp32_precision = "tf32"
        try:
            with h3_lora._strict_cuda_matmul(True):
                assert backend.fp32_precision == "ieee"
                if fail:
                    raise RuntimeError("simulated merge failure")
        except RuntimeError as error:
            assert fail and str(error) == "simulated merge failure"
        assert backend.fp32_precision == "tf32"
        assert calls[0] == ("cuda", False)
        if not fail:
            assert calls[-1] == "exited"
    finally:
        backend.fp32_precision = previous


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bad_value", [None, float("nan"), float("inf"), -float("inf")])
def test_cuda_dispatch_chunks_transfers_and_defers_finite_sync_with_mocked_device(monkeypatch, bad_value, dtype):
    """Exercise CUDA dispatch with CPU-backed transfers; real CUDA coverage below is hardware-gated."""
    original = torch.arange(21, dtype=torch.float32).reshape(7, 3).to(dtype)
    base = original.clone()
    live = original.clone()
    pointer = live.data_ptr()
    a = torch.tensor([[0.25, 0.5, 0.75]])
    b = torch.arange(7, dtype=torch.float32).reshape(7, 1)
    if bad_value is not None:
        a[0, 0] = bad_value
    second_a, second_b = torch.ones_like(a), torch.ones_like(b)
    transfers, boolean_reads, stages, stage_peaks = [], [], [], []
    base_storage = base.untyped_storage().data_ptr()
    tensor_to, tensor_bool, tensor_ones = torch.Tensor.to, torch.Tensor.__bool__, torch.ones

    class DeviceView:
        device = torch.device("cuda")
        dtype = live.dtype

        def __getitem__(self, item):
            return live[item]

        def copy_(self, value, **kwargs):
            return live.copy_(value, **kwargs)

    def to_cpu_for_test(tensor, *args, **kwargs):
        is_base = False
        if kwargs.get("device") == torch.device("cuda"):
            storage = tensor.untyped_storage().data_ptr()
            is_base = storage == base_storage
            transfers.append((tuple(tensor.shape), kwargs.get("non_blocking"), storage, kwargs.get("dtype")))
            kwargs["device"] = torch.device("cpu")
        result = tensor_to(tensor, *args, **kwargs)
        if is_base:
            # Simulate a separate device allocation and verify the old stage is released before the next.
            assert not any(stage() is not None for stage in stages)
            result = result.clone()
            stages.append(weakref.ref(result))
            stage_peaks.append(result.numel() * result.element_size())
        return result

    def ones_on_cpu(*args, **kwargs):
        if kwargs.get("device") == torch.device("cuda"):
            kwargs["device"] = torch.device("cpu")
        return tensor_ones(*args, **kwargs)

    def record_bool(tensor):
        if tensor.dtype == torch.bool and tensor.ndim == 0:
            boolean_reads.append(True)
        return tensor_bool(tensor)

    monkeypatch.setattr(h3_lora, "_ROWS_PER_CHUNK", 2)
    monkeypatch.setattr(h3_lora, "_CUDA_BASE_STAGE_BYTES", 3 * 3 * original.element_size())
    monkeypatch.setattr(torch.Tensor, "to", to_cpu_for_test)
    monkeypatch.setattr(torch.Tensor, "__bool__", record_bool)
    monkeypatch.setattr(torch, "ones", ones_on_cpu)
    updates = [((a, b), 0.5), ((second_a, second_b), -0.25)]
    if bad_value is None:
        h3_lora._merge_weight(DeviceView(), base, updates, "mock.weight")
        expected = (original.float() + (b @ a) * 0.5 + (second_b @ second_a) * -0.25).to(live.dtype)
        assert torch.equal(live, expected)
    else:
        with pytest.raises(ValueError, match="overflow"):
            h3_lora._merge_weight(DeviceView(), base, updates, "mock.weight")
    assert boolean_reads == [True]  # Multiple stages/chunks, one target-level host synchronization.
    assert transfers and all(non_blocking for _, non_blocking, _, _ in transfers)
    base_transfers = [item for item in transfers if item[2] == base_storage]
    assert [shape for shape, *_ in base_transfers] == [(3, 3), (3, 3), (1, 3)]
    assert all(requested_dtype is None for _, _, _, requested_dtype in base_transfers)
    assert max(stage_peaks) <= h3_lora._CUDA_BASE_STAGE_BYTES
    assert not any(stage() is not None for stage in stages)
    for factor in (a, b, second_a, second_b):
        assert sum(storage == factor.untyped_storage().data_ptr() for _, _, storage, _ in transfers) == 1
    assert torch.equal(base, original) and live.data_ptr() == pointer
    h3_lora._merge_weight(DeviceView(), base, [], "mock.weight")
    assert torch.equal(live, original) and live.data_ptr() == pointer


def test_cuda_staging_rejects_a_row_larger_than_its_bound_before_writing(monkeypatch):
    monkeypatch.setattr(h3_lora, "_CUDA_BASE_STAGE_BYTES", 8)
    base = torch.zeros(2, 4)
    param = SimpleNamespace(device=torch.device("cuda"), dtype=torch.float32)
    updates = [((torch.ones(1, 4), torch.ones(2, 1)), 1.0)]
    with pytest.raises(ValueError, match="larger than the CUDA staging budget"):
        h3_lora._merge_weight_cuda(param, base, updates, "too.wide")
    assert torch.equal(base, torch.zeros_like(base))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA runtime and GPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_switches_restore_exact_base_with_stable_storage_and_custom_stack(configured, dtype):
    model = TinyTransformer(dtype)
    originals = {key: param.detach().clone() for key, param in model.named_parameters()}
    h3_lora.apply_lora(model)
    model.to("cuda")
    pointers = {key: param.data_ptr() for key, param in model.named_parameters()}
    ordinary = [adapter("first", ["left"], 0.5), adapter("second", ["left", "right"], -0.25)]
    observed = {}
    previous = torch.backends.cuda.matmul.fp32_precision
    try:
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for name in ["larry_v4", "off", "lightx"] * 3:
                h3_lora.set_active(model, name, custom_adapters=ordinary)
                assert torch.backends.cuda.matmul.fp32_precision == "tf32"
                assert torch.is_autocast_enabled("cuda")
                current = {key: param.detach().cpu() for key, param in model.named_parameters()}
                if name in observed:
                    assert all(torch.equal(current[key], observed[name][key]) for key in current)
                observed[name] = current
            h3_lora.set_active(model, "off", custom_adapters=[])
        for key, param in model.named_parameters():
            assert torch.equal(param.cpu(), originals[key])
            assert param.data_ptr() == pointers[key]
            assert torch.equal(model._lora_state["base_weights"][key], originals[key])
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous
