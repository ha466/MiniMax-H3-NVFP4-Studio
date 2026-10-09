"""Cross-mode contracts without model downloads or GPU bookings."""

from contextlib import contextmanager
import os
import sys
import tempfile
import time
import types
import uuid

import pytest
import torch
from PIL import Image

from test_app_contract import load_functions, FakeGenerator, FakeTensor, ObservedLock


def namespace(**overrides):
    values = dict(CANVASES={"test": (64, 96)}, DEFAULT_CANVAS="test", MIN_UI_DURATION=2,
                  MAX_UI_DURATION=14, FPS=24, FRAMES_PER_CHUNK=17, LATENTS_PER_CHUNK=5,
                  os=os, tempfile=tempfile, time=time, uuid=uuid)
    values.update(overrides)
    return load_functions("generate", "snap_frames", "_validate_request", "_resolve_lora",
                          "_uploaded_path", "_fit_keyframe", "_packed_rows", "_default_turbo", **values)


@pytest.fixture
def flow(monkeypatch, tmp_path):
    import h3_custom_lora

    events = []
    prepared = [{"label": "owner/style@commit/style.safetensors", "scale": 0.6}]
    def prepare(config, transformer):
        events.append(("prepare", config))
        return prepared

    monkeypatch.setattr(h3_custom_lora, "prepare_adapters", prepare)
    utils = types.ModuleType("diffusers.utils")
    utils.encode_video = lambda frames, **kw: events.append(("mux", kw))
    monkeypatch.setitem(sys.modules, "diffusers.utils", utils)
    def encode(*args, **kwargs):
        events.append(("encode", args, kwargs))
        return torch.zeros(1, 8, 4), torch.zeros(8), {"height": "64", "width": "96", "num_frames": str(args[4])}, {"num_text_tokens": 8}
    def gpu(*args):
        events.append(("gpu", args))
        return "frames", "audio", 32000, args[9], {"lora_seconds": 0, "placement_seconds": 1,
                                                  "pipeline_seconds": 3, "worker_seconds": 4, "denoise_iterations": 5}
    transformer = types.SimpleNamespace(_lora_state={"active": "larry_v4", "sets": {"larry_v4": {}}})
    ns = namespace(PIPE=types.SimpleNamespace(transformer=transformer), REF_PIPE=object(), LOAD_ERROR=None,
                   OUTPUT_DIR=str(tmp_path / "output"), FileData=types.SimpleNamespace,
                   encode_remote=encode, _generate=gpu)
    return ns, events, prepared


def test_reference_mode_orders_media_and_passes_custom_stack_before_gpu(flow, monkeypatch):
    import h3_reference

    ns, events, prepared = flow
    refs = [{"kind": kind, "path": kind, "name": kind, "labels": [kind]} for kind in ("image", "audio", "video")]
    def grouped(images, audio, video):
        assert (images, audio, video) == (["i"], ["a"], ["v"])
        return refs
    monkeypatch.setattr(h3_reference, "grouped_references", grouped)
    monkeypatch.setattr(h3_reference, "resolve_num_frames", lambda refs, frames: frames)
    monkeypatch.setattr(h3_reference, "reference_rows", lambda refs, frames: 100)
    result = ns["generate"]("Use all references", mode="reference", reference_images=["i"],
                            reference_videos=["v"], reference_audios=["a"], custom_loras="custom", ip_token="caller")
    assert [event[0] for event in events] == ["prepare", "encode", "gpu", "mux"]
    assert events[1][2] == {"rewrite_prompt": False, "ip_token": "caller", "references": refs}
    args = events[2][1]
    assert args[2:4] == (None, None)
    assert args[9:12] == ("larry_v4", "reference", refs)
    assert args[12] is prepared
    assert "experimental shared-weight" in result[1]
    assert "custom LoRAs" in result[1]
    assert "LoRA 0.0s" in result[1]
    assert "5 denoise iterations" in result[1]
    assert "s/step" not in result[1]


def test_keyframe_keeps_selected_canvas_and_original_and_cleans_copy_on_failure(flow, tmp_path):
    ns, events, _ = flow
    source = tmp_path / "original.png"
    Image.new("RGB", (60, 100), "red").save(source)
    original = source.read_bytes()
    copies = []
    def failed_encode(prompt, first, last, canvas, frames, **kw):
        copies.append(first)
        assert first != str(source)
        assert canvas == "test"
        with Image.open(first) as image:
            assert image.size == (96, 64)
        raise RuntimeError("conditioner unavailable")
    ns["encode_remote"] = failed_encode
    with pytest.raises(RuntimeError, match="conditioner unavailable"):
        ns["generate"]("A portrait", image_path=str(source))
    assert source.read_bytes() == original
    assert copies and not os.path.exists(copies[0])
    assert not any(event[0] == "gpu" for event in events)


@pytest.mark.parametrize("kwargs, message", [
    ({"mode": "reference", "image_path": "keyframe"}, "First/last keyframes"),
    ({"reference_images": ["image"]}, "Switch to Reference"),
    ({"duration": float("nan")}, "Duration"),
    ({"steps": 3.5}, "Steps"),
    ({"seed": 2**53}, "Seed"),
    ({"canvas": "unsupported"}, "canvas"),
    ({"mode": "unknown"}, "mode"),
])
def test_invalid_request_is_rejected_before_download_or_gpu(flow, kwargs, message):
    ns, events, _ = flow
    with pytest.raises(ValueError, match=message):
        ns["generate"]("test", **kwargs)
    assert not events


def test_conditioner_geometry_and_sequence_limits_prevent_gpu_booking(flow):
    ns, events, _ = flow
    ns["encode_remote"] = lambda *a, **kw: (torch.empty(1, 300000, 1), None,
                                             {"height": 64, "width": 96, "num_frames": 124}, {})
    with pytest.raises(ValueError, match="Reduce reference count"):
        ns["generate"]("test")
    assert not any(event[0] == "gpu" for event in events)
    ns["encode_remote"] = lambda *a, **kw: (None, None, {"height": 96, "width": 64, "num_frames": 124}, {})
    with pytest.raises(RuntimeError, match="different canvas"):
        ns["generate"]("test")


def test_packed_rows_include_generated_audio_text_and_keyframes():
    rows = namespace()["_packed_rows"](torch.zeros(1, 9, 1), object(), None, 64, 96, 56)
    assert rows == (17 + 1) * 6 + 9 + round(56 / 24 * 40) * 2


@pytest.mark.parametrize("placement, merge_device", [("pack", "cuda"), ("lazy", "cuda"), ("offload", "cpu")])
def test_duration_accounts_for_reference_encoding_and_custom_merge(monkeypatch, placement, merge_device):
    import h3_lora
    import h3_reference

    prepared = [object()]
    seen_devices = []
    def allowance(model, adapters, *, merge_device):
        seen_devices.append(merge_device)
        return 90 if adapters is prepared else 0
    monkeypatch.setattr(h3_lora, "switch_time_allowance", allowance)
    monkeypatch.setattr(h3_reference, "reference_rows", lambda refs, frames: 12000 if refs else 0)
    ns = namespace()
    ns = load_functions("get_duration", **ns, PIPE=object(), PLACEMENT=placement, _DUR_B=1.1745e-4, _DUR_C=3.8396e-9,
                        _DECODE_BASE=15, _DECODE_PER_DEFAULT_CANVAS=15,
                        _DEFAULT_CANVAS_PIXELS=960 * 544 * 124, _PLACEMENT_ALLOWANCE=12, _PAD=10)
    args = (torch.zeros(1, 9, 1), None, None, None, 64, 96, 56, 28, 42)
    basic = ns["get_duration"](*args)
    ref = ns["get_duration"](*args, mode="reference", references=[{}], custom_adapters=prepared)
    assert ref > basic + 90
    assert seen_devices == [merge_device, merge_device]


def test_reference_worker_uses_shared_pipeline_and_active_stack_under_lock(monkeypatch):
    import h3_lora
    import h3_reference

    lock = ObservedLock()
    base = types.SimpleNamespace(transformer=object())
    prepared, decoded, refs = [object()], [object()], [object()]
    def switch(transformer, name, custom_adapters):
        assert lock.held_by_current_thread and transformer is base.transformer
        assert custom_adapters is prepared
        return name
    def build(actual):
        assert lock.held_by_current_thread and actual is refs
        return decoded
    def pipeline(**kwargs):
        assert lock.held_by_current_thread
        assert kwargs["references"] is decoded
        assert "image" not in kwargs and "last_image" not in kwargs
        assert kwargs["output_type"] == "np"
        return {"videos": ["video"], "audio": [FakeTensor()], "sampling_rate": 32000}
    monkeypatch.setattr(h3_lora, "set_active", switch)
    monkeypatch.setattr(h3_reference, "build_references", build)
    monkeypatch.setattr(torch, "Generator", FakeGenerator)
    # An unrelated adapter must not import the DMAD sampler or its dependencies.
    monkeypatch.setitem(sys.modules, "h3_dmad", None)
    ns = load_functions("_generate", "_generate_locked", PIPE=base, REF_PIPE=pipeline,
                        PLACEMENT="offload", _MODEL_LOCK=lock, time=time)
    output = ns["_generate"](FakeTensor(), "tags", None, None, 64, 96, 56, 28, 42,
                             "off", "reference", refs, prepared)
    assert output[0] == "video" and output[3] == "off"


@pytest.mark.parametrize("mode", ["basic", "reference"])
@pytest.mark.parametrize("steps", [4, 8, 12])
@pytest.mark.parametrize("fails", [False, True])
def test_dmad_worker_scopes_sampler_to_selected_pipeline_and_preserves_generator(monkeypatch, mode, steps, fails):
    import h3_lora
    import h3_reference

    lock = ObservedLock()
    events, refs, decoded = [], [object()], [object()]
    initial_schedulers, adapted_schedulers = (object(), object()), (object(), object())
    generator_seen = []

    class Pipeline:
        def __init__(self, name, transformer):
            self.name, self.transformer = name, transformer
            self.scheduler, self.audio_scheduler = initial_schedulers

        def __call__(self, **kwargs):
            assert lock.held_by_current_thread
            assert self is selected
            assert (self.scheduler, self.audio_scheduler) == adapted_schedulers
            assert kwargs["generator"] is generator_seen[0]
            assert kwargs["generator"].seed == 42
            assert kwargs["num_inference_steps"] == steps
            if mode == "basic":
                assert (kwargs["image"], kwargs["last_image"]) == ("first", "last")
                assert "references" not in kwargs
            else:
                assert kwargs["references"] is decoded and kwargs["output_type"] == "np"
                assert "image" not in kwargs and "last_image" not in kwargs
            events.append("pipeline")
            if fails:
                raise RuntimeError("simulated denoising failure")
            return {"videos": ["video"], "audio": [FakeTensor()], "sampling_rate": 32000,
                    "timesteps": list(range(steps))}

    base = Pipeline("basic", object())
    reference = Pipeline("reference", base.transformer)
    selected = reference if mode == "reference" else base
    other = base if mode == "reference" else reference

    def switch(transformer, name):
        assert lock.held_by_current_thread and transformer is base.transformer
        assert name == "dmad"
        events.append("switch")
        return name

    def build(actual):
        assert lock.held_by_current_thread and actual is refs
        return decoded

    @contextmanager
    def sampling(pipeline, generator):
        assert lock.held_by_current_thread and pipeline is selected
        assert isinstance(generator, FakeGenerator)
        assert (other.scheduler, other.audio_scheduler) == initial_schedulers
        generator_seen.append(generator)
        events.append("enter")
        pipeline.scheduler, pipeline.audio_scheduler = adapted_schedulers
        try:
            yield
        finally:
            assert lock.held_by_current_thread
            pipeline.scheduler, pipeline.audio_scheduler = initial_schedulers
            events.append("exit")

    monkeypatch.setitem(sys.modules, "h3_dmad", types.SimpleNamespace(dmad_sampling=sampling))
    monkeypatch.setattr(h3_lora, "set_active", switch)
    monkeypatch.setattr(h3_reference, "build_references", build)
    monkeypatch.setattr(torch, "Generator", FakeGenerator)
    ns = load_functions("_generate", "_generate_locked", PIPE=base, REF_PIPE=reference,
                        PLACEMENT="offload", _MODEL_LOCK=lock, time=time)
    args = (FakeTensor(), "tags", "first", "last", 64, 96, 56, steps, 42, "dmad", mode, refs)
    if fails:
        with pytest.raises(RuntimeError, match="simulated denoising failure"):
            ns["_generate"](*args)
    else:
        output = ns["_generate"](*args)
        assert output[0] == "video" and output[3] == "dmad"
        assert output[4]["denoise_iterations"] == steps
    assert events == ["switch", "enter", "pipeline", "exit"]
    assert not lock.held_by_current_thread
    for pipeline in (base, reference):
        assert (pipeline.scheduler, pipeline.audio_scheduler) == initial_schedulers


@pytest.mark.parametrize("placement", ["pack", "lazy"])
def test_worker_places_transformer_before_merge_and_batches_vae_copies(monkeypatch, placement):
    import h3_lora

    events = []
    class Model:
        def __init__(self, name):
            self.name = name
        def to(self, device, non_blocking=False):
            events.append((self.name, device, non_blocking))
            return self
    class Pipeline:
        transformer, vae, audio_vae = Model("transformer"), Model("vae"), Model("audio_vae")
        def __call__(self, **kwargs):
            events.append("pipeline")
            return {"videos": ["video"], "audio": [FakeTensor()], "sampling_rate": 32000,
                    "timesteps": [0.9, 0.5, 0.1]}
    fake_torch = types.ModuleType("torch")
    fake_torch.Generator = FakeGenerator
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: events.append("sync"))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "h3_dmad", None)
    def switch(*args):
        events.append("switch")
        return "larry_v4"
    monkeypatch.setattr(h3_lora, "set_active", switch)
    ns = load_functions("_generate", "_generate_locked", PIPE=Pipeline(), PLACEMENT=placement,
                        _MODEL_LOCK=ObservedLock(), time=time)
    output = ns["_generate"](FakeTensor(), "tags", None, None, 64, 96, 56, 4, 42, "larry_v4")
    first = events.index(("vae", "cuda", True))
    assert events[first:first + 4] == [("vae", "cuda", True), ("audio_vae", "cuda", True), "sync", "pipeline"]
    if placement == "lazy":
        assert events.index(("transformer", "cuda", True)) < events.index("switch")
    assert output[4]["denoise_iterations"] == 3
    assert output[4]["lora_seconds"] >= 0


def test_encode_remote_uses_reference_endpoint_and_preserves_tensor_wire(monkeypatch, tmp_path):
    import gradio_client
    from safetensors.torch import save_file

    path = tmp_path / "prompt.safetensors"
    save_file({"prompt_embeds": torch.ones(1, 3, 4), "text_token_tags": torch.arange(3)}, str(path),
              metadata={"height": "64", "width": "96", "num_frames": "56"})
    calls = []
    client = types.SimpleNamespace(predict=lambda **kw: (calls.append(kw) or str(path), {"num_text_tokens": 3}))
    monkeypatch.setattr(gradio_client, "handle_file", lambda path: {"uploaded": path})
    def connect(token):
        assert token == "caller"
        return client
    encode = load_functions("encode_remote", conditioner_client=connect)["encode_remote"]
    embeds, tags, metadata, plan = encode("test", None, None, "test", 56, ip_token="caller",
                                         references=[{"kind": "image", "path": "i"}, {"kind": "audio", "path": "a"}])
    assert calls == [dict(prompt="test", canvas="test", num_frames=56, rewrite_prompt=False,
                          media=[{"uploaded": "i"}, {"uploaded": "a"}], kinds="image,audio", api_name="/encode_ref2va")]
    assert embeds.shape == (1, 3, 4) and tags.tolist() == [0, 1, 2]
    assert metadata["num_frames"] == "56"


def test_real_gradio_schema_supports_nested_uploaded_files_and_hides_request(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    from gradio import Blocks, Request
    from gradio.data_classes import FileData
    from gradio.events import api

    calls = []
    ns = load_functions("_generate_api", "inspect_lora", "reference_plan", DEFAULT_CANVAS="test",
                        FileData=FileData, Request=Request, generate=lambda *a, **kw: calls.append((a, kw)))
    with Blocks(mode="server", analytics_enabled=False) as blocks:
        for name in ("_generate_api", "inspect_lora", "reference_plan"):
            api(fn=ns[name], api_name=name.removeprefix("_"))
    info = blocks.get_api_info()["named_endpoints"]
    params = {param["parameter_name"]: param for param in info["/generate_api"]["parameters"]}
    assert "request" not in params
    for name in ("reference_images", "reference_audios", "reference_videos"):
        assert "FileData" in str(params[name]["type"])
    refs = [FileData(path="uploaded.png")]
    ns["_generate_api"]("test", mode="reference", reference_images=refs, custom_loras="[]",
                        request=types.SimpleNamespace(headers={"x-ip-token": "caller"}))
    assert calls[0][1]["reference_images"] is refs
    assert calls[0][1]["ip_token"] == "caller"
