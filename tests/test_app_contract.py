"""App contracts without importing app.py, downloading weights, or initializing Spaces."""

import ast
import copy
from pathlib import Path
import sys
import threading
import time
import types

import pytest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def app_tree():
    return ast.parse(APP_PATH.read_text(encoding="utf-8"), filename=str(APP_PATH))


def load_functions(*names, **namespace):
    """Execute only selected function definitions, removing app/Spaces decorators."""
    functions = []
    for node in app_tree().body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            function = copy.deepcopy(node)
            function.decorator_list = []
            functions.append(function)
    assert {function.name for function in functions} == set(names)
    module = ast.Module(body=functions, type_ignores=[])
    exec(compile(module, str(APP_PATH), "exec"), namespace)
    return namespace


def test_single_launch_preserves_server_and_output_access():
    launches = [
        node
        for node in ast.walk(app_tree())
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "app"
        and node.func.attr == "launch"
    ]
    assert len(launches) == 1
    calls = []
    app = types.SimpleNamespace(launch=lambda *args, **kwargs: calls.append((args, kwargs)))
    eval(compile(ast.Expression(body=launches[0]), str(APP_PATH), "eval"), {"app": app, "OUTPUT_DIR": "/generated"})
    assert calls == [
        ((), {"show_error": True, "allowed_paths": ["/generated"], "server_name": "0.0.0.0", "server_port": 7860})
    ]


@pytest.mark.parametrize("name", ["larry", "larry_v4", "lightx", "dmad", "off"])
@pytest.mark.parametrize("legacy", [True, False])
def test_explicit_adapter_overrides_legacy_flag(name, legacy):
    resolve = load_functions("_resolve_lora")["_resolve_lora"]
    assert resolve(name, legacy) == name


@pytest.mark.parametrize("legacy, expected", [(True, "larry"), (False, "off")])
def test_empty_adapter_preserves_legacy_mapping(legacy, expected):
    resolve = load_functions("_resolve_lora")["_resolve_lora"]
    assert resolve("", legacy) == expected


@pytest.mark.parametrize("name", ["typo", "Larry v4", "larry_v5"])
def test_unknown_explicit_adapter_is_rejected(name):
    resolve = load_functions("_resolve_lora")["_resolve_lora"]
    with pytest.raises(ValueError, match="larry_v4"):
        resolve(name, True)


def config_namespace(monkeypatch, pipe):
    return load_functions(
        "studio_config", "_default_turbo",
        PIPE=pipe,
        REF_PIPE=object() if pipe is not None else None,
        CANVASES={"landscape": (544, 960), "square": (544, 544)},
        DEFAULT_CANVAS="landscape",
        MIN_UI_DURATION=2,
        MAX_UI_DURATION=14,
    )


def test_studio_config_uses_loaded_adapter_metadata(monkeypatch):
    sets = {
        "larry": {"display_name": "Original Larry", "label": "repo/original.safetensors", "steps": 9},
        "larry_v4": {"display_name": "Larry v4 (step600 EMA)", "label": "repo/v4.safetensors", "steps": 7},
        "dmad": {"display_name": "DMAD Full Critic (4-step)", "label": "repo/dmad.safetensors", "steps": 4,
                 "sampler": "dmad"},
    }
    pipe = types.SimpleNamespace(transformer=types.SimpleNamespace(_lora_state={"sets": sets, "active": "larry_v4"}))
    config = config_namespace(monkeypatch, pipe)["studio_config"]()
    assert config["canvases"] == ["landscape", "square"]
    assert config["default_canvas"] == "landscape"
    assert (config["min_duration"], config["max_duration"]) == (2, 14)
    assert config["default_lora"] == "larry_v4"
    assert config["mode_settings"]["reference"]["default_lora"] == "larry_v4"
    assert config["mode_settings"]["reference"]["default_steps"] == 7
    assert config["loras"] == {
        "larry": {"label": "Original Larry", "source": "repo/original.safetensors", "steps": 9},
        "larry_v4": {"label": "Larry v4 (step600 EMA)", "source": "repo/v4.safetensors", "steps": 7},
        "dmad": {"label": "DMAD Full Critic (4-step)", "source": "repo/dmad.safetensors", "steps": 4,
                 "sampler": "dmad"},
        "off": {"label": "Off (base model)", "steps": 28},
    }
    assert config["mode_settings"]["basic"]["loras"] == config["loras"]
    assert config["mode_settings"]["reference"]["loras"] == config["loras"]


@pytest.mark.parametrize("pipe", [None, types.SimpleNamespace(transformer=types.SimpleNamespace())])
def test_studio_config_before_adapter_load(monkeypatch, pipe):
    config = config_namespace(monkeypatch, pipe)["studio_config"]()
    assert config["default_lora"] == "off"
    assert config["loras"] == {"off": {"label": "Off (base model)", "steps": 28}}


@pytest.mark.parametrize("active,sets,expected", [
    ("larry_v4", {"larry_v4": {}, "larry": {}}, "larry_v4"),
    ("lightx", {"larry_v4": {}, "lightx": {}}, "lightx"),
    ("dmad", {"larry_v4": {}, "dmad": {}}, "dmad"),
    ("off", {"larry_v4": {}, "larry": {}}, "larry_v4"),
    ("off", {"larry_v4": {}, "dmad": {}}, "larry_v4"),
    ("off", {"larry": {}}, "larry"),
    ("off", {"dmad": {}}, "dmad"),
    ("off", {}, "off"),
])
def test_accelerated_default_follows_premerged_or_available_weights(active, sets, expected):
    pipe = types.SimpleNamespace(transformer=types.SimpleNamespace(_lora_state={"active": active, "sets": sets}))
    assert load_functions("_default_turbo", PIPE=pipe)["_default_turbo"]() == expected


class ObservedLock:
    """A real RLock with events exposing when the second request attempts acquisition."""

    def __init__(self):
        self.lock = threading.RLock()
        self.local = threading.local()
        self.second_attempt = threading.Event()

    @property
    def held_by_current_thread(self):
        return getattr(self.local, "held", False)

    def __enter__(self):
        if threading.current_thread().name == "second-request":
            self.second_attempt.set()
        self.lock.acquire()
        self.local.held = True
        return self

    def __exit__(self, *exc):
        self.local.held = False
        self.lock.release()


class FakeTensor:
    def to(self, device):
        return self

    def cpu(self):
        return self


class FakeGenerator:
    def __init__(self, device):
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


def generation_namespace(monkeypatch, pipe, lock, switch):
    torch = types.ModuleType("torch")
    torch.Generator = FakeGenerator
    lora = types.ModuleType("h3_lora")
    lora.set_active = switch
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "h3_lora", lora)
    return load_functions(
        "_generate", "_generate_locked", PIPE=pipe, PLACEMENT="offload", _MODEL_LOCK=lock, time=time
    )


def call_generate(generate, seed, lora):
    return generate(FakeTensor(), "tags", None, None, 544, 960, 124, 6, seed, lora)


def test_model_lock_covers_switch_and_entire_inference(monkeypatch):
    lock = ObservedLock()
    first_inference = threading.Event()
    release_first = threading.Event()
    second_switch = threading.Event()
    events, results, errors = [], {}, []
    transformer = types.SimpleNamespace(active="off")

    def switch(model, name):
        assert lock.held_by_current_thread, "Adapter switch ran outside the model lock"
        model.active = name
        events.append(("switch", name))
        if name == "larry_v4":
            second_switch.set()
        return name

    class Pipeline:
        def __call__(self, **kwargs):
            assert lock.held_by_current_thread, "Inference ran outside the model lock"
            active = self.transformer.active
            events.append(("start", active))
            if kwargs["generator"].seed == 1:
                first_inference.set()
                assert release_first.wait(5), "First inference was not released"
            assert self.transformer.active == active, "Adapter changed during inference"
            events.append(("end", active))
            return {"videos": [active], "audio": [FakeTensor()], "sampling_rate": 32000}

    pipe = Pipeline()
    pipe.transformer = transformer
    generate = generation_namespace(monkeypatch, pipe, lock, switch)["_generate"]

    def run(seed, name):
        try:
            results[seed] = call_generate(generate, seed, name)
        except BaseException as error:
            errors.append(error)

    first = threading.Thread(target=run, args=(1, "larry"), daemon=True)
    second = threading.Thread(target=run, args=(2, "larry_v4"), name="second-request", daemon=True)
    first.start()
    try:
        assert first_inference.wait(5), "First request did not reach inference"
        second.start()
        assert lock.second_attempt.wait(5), "Second request did not attempt the model lock"
        assert not second_switch.wait(0.1), "Second request switched during the first inference"
    finally:
        release_first.set()
        first.join(5)
        if second.ident is not None:
            second.join(5)
    assert not first.is_alive() and not second.is_alive()
    assert not errors
    assert events == [
        ("switch", "larry"), ("start", "larry"), ("end", "larry"),
        ("switch", "larry_v4"), ("start", "larry_v4"), ("end", "larry_v4"),
    ]
    assert (results[1][0], results[1][3]) == ("larry", "larry")
    assert (results[2][0], results[2][3]) == ("larry_v4", "larry_v4")


def test_generation_exception_releases_lock_for_another_thread():
    lock = threading.RLock()
    completed = threading.Event()
    results, errors = [], []

    def generate_locked(*args):
        if args[9] == "larry":
            raise RuntimeError("Inference failed")
        return args[9]

    generate = load_functions("_generate", _MODEL_LOCK=lock, _generate_locked=generate_locked)["_generate"]
    with pytest.raises(RuntimeError, match="Inference failed"):
        call_generate(generate, 1, "larry")

    def retry():
        try:
            results.append(call_generate(generate, 2, "larry_v4"))
        except BaseException as error:
            errors.append(error)
        finally:
            completed.set()

    thread = threading.Thread(target=retry, daemon=True)
    thread.start()
    assert completed.wait(5), "The failed request left the model lock held"
    thread.join(5)
    assert not thread.is_alive()
    assert not errors
    assert results == ["larry_v4"]
