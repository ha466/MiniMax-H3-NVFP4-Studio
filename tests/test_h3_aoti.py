"""CPU-only regressions for AoTI weight binding; no Spaces worker or compiled package is needed."""

import copy
import sys
import types
from weakref import WeakSet

import pytest
import torch

import h3_aoti


class TinyBlock(torch.nn.Module):
    def __init__(self, weight=2.0):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([weight]))
        self.register_buffer("offset", torch.tensor([1.0]))

    def forward(self, hidden_states, temb):
        return hidden_states * self.weight + self.offset


def make_transformer(*weights):
    transformer = torch.nn.Module()
    transformer.transformer_blocks = torch.nn.ModuleList(TinyBlock(weight) for weight in weights)
    return transformer


@pytest.fixture
def loader(monkeypatch):
    calls = []

    class FakeLazyAOTIModel:
        def __init__(self, path):
            self.path = path

        def __call__(self, weights, check_full_update, hidden_states, temb, *rest):
            calls.append({"weights": weights, "refresh": check_full_update, "temb_rows": temb.shape[0]})
            return hidden_states * weights["weight"] + weights["offset"]

    aoti = types.ModuleType("spaces.zero.torch.aoti")
    aoti.LazyAOTIModel = FakeLazyAOTIModel
    aoti._shallow_clone_module = copy.copy
    for name in ("spaces", "spaces.zero", "spaces.zero.torch"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "spaces.zero.torch.aoti", aoti)

    binding_patch = types.ModuleType("spaces_constant_binding_patch")
    binding_patch.apply_spaces_constant_binding_patch = lambda: None
    monkeypatch.setitem(sys.modules, "spaces_constant_binding_patch", binding_patch)

    flatten = types.ModuleType("torch._functorch._aot_autograd.subclass_parametrization")
    flatten.unwrap_tensor_subclass_parameters = lambda module: None
    monkeypatch.setitem(sys.modules, flatten.__name__, flatten)

    monkeypatch.setattr(h3_aoti, "AOTI", True)
    monkeypatch.setattr(h3_aoti, "_LOADED", WeakSet())
    monkeypatch.setattr(h3_aoti, "_RUNTIME_STATUS", ("requested", "waiting"))
    return calls


def run(block):
    return block(torch.full((1, h3_aoti.MIN_SEQUENCE_ROWS, 1), 3.0), torch.ones(1, 2))[0, 0, 0]


@pytest.mark.parametrize("rows", [2047, 262145])
def test_out_of_range_sequence_never_reaches_compiled_runtime(loader, tmp_path, rows):
    transformer = make_transformer(2.0)
    h3_aoti.patch_blocks(transformer, tmp_path)
    with pytest.raises(ValueError, match="sequence rows"):
        transformer.transformer_blocks[0](torch.empty(1, rows, 1), torch.ones(1, 2))
    assert not loader


def test_each_block_uses_its_own_weights_without_rebuilding_unchanged_bindings(loader, tmp_path):
    transformer = make_transformer(2.0, 4.0)
    h3_aoti.patch_blocks(transformer, tmp_path)
    assert "**ready**" in h3_aoti.status(transformer)
    assert run(transformer.transformer_blocks[0]).item() == 7.0
    assert run(transformer.transformer_blocks[1]).item() == 13.0
    assert run(transformer.transformer_blocks[0]).item() == 7.0
    assert loader[0]["weights"] is loader[2]["weights"]
    assert loader[0]["weights"] is not loader[1]["weights"]
    assert [call["refresh"] for call in loader] == [True, True, False]
    assert all(call["temb_rows"] == h3_aoti.TEMB_ROWS for call in loader)
    assert "**on**" in h3_aoti.status(transformer)


@pytest.mark.parametrize("change", ["storage", "parameter", "dtype", "in_place", "buffer"])
def test_live_parameter_and_buffer_changes_refresh_binding(loader, tmp_path, change):
    transformer = make_transformer(2.0)
    block = transformer.transformer_blocks[0]
    h3_aoti.patch_blocks(transformer, tmp_path)
    run(block)

    if change == "storage":
        block.weight.data = torch.tensor([5.0])
    elif change == "parameter":
        block.weight = torch.nn.Parameter(torch.tensor([5.0]))
    elif change == "dtype":
        block.to(dtype=torch.float64)
    elif change == "in_place":
        with torch.no_grad():
            block.weight.copy_(torch.tensor([5.0]))
    else:
        block.offset = torch.tensor([10.0])

    result = run(block)
    assert result.item() == (7.0 if change == "dtype" else 16.0)
    assert loader[-1]["weights"] is not loader[0]["weights"]
    assert loader[-1]["refresh"] is True
    assert loader[-1]["weights"]["weight"].data_ptr() == block.weight.data_ptr()
    if change == "dtype":
        assert loader[-1]["weights"]["weight"].dtype == torch.float64


def test_explicit_invalidation_rebinds_all_blocks_without_copying_weights(loader, tmp_path):
    transformer = make_transformer(2.0, 4.0)
    assert h3_aoti.invalidate_weights(transformer) == 0
    h3_aoti.patch_blocks(transformer, tmp_path)
    for block in transformer.transformer_blocks:
        run(block)
    old_weights = [call["weights"] for call in loader]
    assert h3_aoti.invalidate_weights(transformer) == 2
    assert h3_aoti.invalidate_weights(transformer) == 0
    for index, block in enumerate(transformer.transformer_blocks):
        run(block)
        assert loader[-1]["weights"] is not old_weights[index]
        assert loader[-1]["weights"]["weight"].data_ptr() == block.weight.data_ptr()
        assert loader[-1]["refresh"] is True


@pytest.mark.parametrize("key", [None, "bf16/torch0.0/sm00/dynamic"])
def test_requested_aoti_reports_hardware_fallback(loader, monkeypatch, key):
    transformer = make_transformer(2.0)
    original = transformer.transformer_blocks[0].forward
    monkeypatch.setattr(h3_aoti, "artifact_key", lambda: key)
    h3_aoti.maybe_load(transformer)
    assert "**eager fallback**" in h3_aoti.status(transformer)
    assert "**on**" not in h3_aoti.status()
    assert transformer.transformer_blocks[0].forward == original


def setup_download(monkeypatch, tmp_path):
    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = lambda **kwargs: str(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(h3_aoti, "artifact_key", lambda: h3_aoti.AOTI_KEY)
    package = tmp_path / h3_aoti.AOTI_KEY / "package" / "submodules" / h3_aoti.BLOCK_CONTAINER / "package.pt2"
    return package


def test_missing_archive_reports_eager_fallback(loader, monkeypatch, tmp_path):
    transformer = make_transformer(2.0)
    setup_download(monkeypatch, tmp_path)
    h3_aoti.maybe_load(transformer)
    assert "**eager fallback**" in h3_aoti.status(transformer)
    assert "no block package" in h3_aoti.status(transformer)


def test_loader_install_error_preserves_eager_forward(loader, monkeypatch, tmp_path):
    transformer = make_transformer(2.0)
    original = transformer.transformer_blocks[0].forward
    package = setup_download(monkeypatch, tmp_path)
    package.parent.mkdir(parents=True)
    package.touch()

    def fail(path):
        raise RuntimeError("incompatible package")

    monkeypatch.setattr(sys.modules["spaces.zero.torch.aoti"], "LazyAOTIModel", fail)
    h3_aoti.maybe_load(transformer)
    assert "**eager fallback**" in h3_aoti.status(transformer)
    assert "incompatible package" in h3_aoti.status(transformer)
    assert transformer.transformer_blocks[0].forward == original
    assert run(transformer.transformer_blocks[0]).item() == 7.0


def test_load_is_idempotent_and_does_not_claim_execution_before_first_forward(loader, monkeypatch, tmp_path):
    transformer = make_transformer(2.0)
    package = setup_download(monkeypatch, tmp_path)
    package.parent.mkdir(parents=True)
    package.touch()
    h3_aoti.maybe_load(transformer)
    patched = transformer.transformer_blocks[0].forward
    h3_aoti.maybe_load(transformer)
    assert transformer.transformer_blocks[0].forward is patched
    assert "**ready**" in h3_aoti.status(transformer)
    run(transformer.transformer_blocks[0])
    assert "**on**" in h3_aoti.status(transformer)


def test_runtime_failure_is_reported_and_not_silently_swallowed(loader, monkeypatch, tmp_path):
    transformer = make_transformer(2.0)

    class FailingModel:
        def __init__(self, path):
            pass

        def __call__(self, *args):
            raise RuntimeError("compiled runtime failed")

    monkeypatch.setattr(sys.modules["spaces.zero.torch.aoti"], "LazyAOTIModel", FailingModel)
    h3_aoti.patch_blocks(transformer, tmp_path)
    with pytest.raises(RuntimeError, match="compiled runtime failed"):
        run(transformer.transformer_blocks[0])
    assert "**error**" in h3_aoti.status(transformer)
    assert transformer.transformer_blocks[0]._h3_aoti_binding == {}


def test_disabled_status_and_unpatched_invalidation_are_safe(loader, monkeypatch):
    transformer = make_transformer(2.0)
    monkeypatch.setattr(h3_aoti, "AOTI", False)
    h3_aoti.maybe_load(transformer)
    assert "**off**" in h3_aoti.status(transformer)
    assert h3_aoti.invalidate_weights(transformer) == 0
