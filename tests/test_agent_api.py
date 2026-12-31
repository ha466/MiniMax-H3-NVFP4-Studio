"""Dummy-backed unit and integration tests for `h3_agent_api.py` (no models or Gradio required)."""

from __future__ import annotations

import ast
import base64
import json
from pathlib import Path
import threading
import time
import types

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

import h3_agent_api as api

CANVASES = {
    "960x544 · 16:9 fast": (544, 960),
    "1280x704 · 16:9": (704, 1280),
    "544x960 · 9:16 fast": (960, 544),
    "544x544 · 1:1 fast": (544, 544),
}
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
TINY_PNG_URI = "data:image/png;base64," + base64.b64encode(TINY_PNG).decode("ascii")


def make_test_app(tmp_path: Path, monkeypatch, generate_fn=None, max_queued: int | None = None):
    if max_queued is not None:
        monkeypatch.setenv("H3_MAX_QUEUED_JOBS", str(max_queued))
    out_dir = tmp_path / "outputs"
    out_dir.mkdir(exist_ok=True)
    calls: list[dict] = []

    def default_generate(**kwargs):
        calls.append(kwargs)
        target = out_dir / f"dummy-{len(calls)}.mp4"
        target.write_bytes(b"\x00\x00\x00\x18ftypmp42dummy-video")
        return types.SimpleNamespace(path=str(target)), f"dummy ok ({kwargs['canvas']})", "refined prompt"

    app = FastAPI()
    log_buf = api.LogBuffer(max_lines=100)
    store = api.register_agent_api(
        app,
        generate_fn=generate_fn or default_generate,
        status_fn=lambda: {"ready": True, "status": "Ready (dummy mode)"},
        config_fn=lambda: {
            "canvases": list(CANVASES),
            "default_canvas": "960x544 · 16:9 fast",
            "min_duration": 2,
            "max_duration": 14,
            "default_lora": "larry_v4",
            "loras": {"larry_v4": {"label": "Larry v4", "steps": 6}, "off": {"label": "Off", "steps": 28}},
        },
        inspect_lora_fn=lambda source, filename="", revision="": {
            "source": source,
            "filename": filename,
            "revision": revision,
            "files": ["adapter.safetensors"],
        },
        canvases=CANVASES,
        default_canvas="960x544 · 16:9 fast",
        min_duration=2,
        max_duration=14,
        output_dir_fn=lambda: str(out_dir),
        model_name_fn=lambda: "minimax-h3-nvfp4",
        log_buffer=log_buf,
    )
    return TestClient(app), store, out_dir, calls


def wait_until_terminal(client: TestClient, video_id: str, headers=None, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/v1/videos/{video_id}", headers=headers or {})
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("completed", "failed", "cancelled"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"Job {video_id} did not reach a terminal state within {timeout}s")


def test_openai_models_and_video_lifecycle(tmp_path, monkeypatch):
    monkeypatch.delenv("H3_API_KEY", raising=False)
    monkeypatch.setenv("H3_PUBLIC_BASE_URL", "https://gpu.example.com")
    client, _store, out_dir, calls = make_test_app(tmp_path, monkeypatch)

    models = client.get("/v1/models")
    assert models.status_code == 200
    assert [m["id"] for m in models.json()["data"]] == ["minimax-h3", "minimax-h3-nvfp4"]

    created = client.post(
        "/v1/videos",
        json={
            "model": "minimax-h3",
            "prompt": "Ocean waves hitting basalt cliffs at sunrise",
            "size": "1280x720",  # nearest 16:9 smaller canvas tie-break -> 960x544
            "seconds": "6",
            "steps": 4,
            "seed": 7,
            "lora": "lightx",
            "input_reference": TINY_PNG_URI,
        },
    )
    assert created.status_code == 200
    job_id = created.json()["id"]
    assert job_id.startswith("vid_")
    assert created.json()["canvas"] == "960x544 · 16:9 fast"
    assert created.json()["inputs"]["has_first_keyframe"] is True

    done = wait_until_terminal(client, job_id)
    assert done["status"] == "completed"
    assert done["progress"] == 100
    assert done["content_url"] == f"https://gpu.example.com/v1/videos/{job_id}/content"
    assert done["refined_prompt"] == "refined prompt"
    # Temp file from data URI must be cleaned up after completion.
    assert not Path(calls[0]["image_path"]).exists()

    listing = client.get("/v1/videos?limit=1")
    assert listing.status_code == 200
    assert listing.json()["has_more"] is False
    assert listing.json()["first_id"] == job_id

    video_resp = client.get(f"/v1/videos/{job_id}/content")
    assert video_resp.status_code == 200
    assert video_resp.headers["content-type"].startswith("video/mp4")
    assert b"ftypmp42" in video_resp.content

    deleted = client.delete(f"/v1/videos/{job_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"id": job_id, "object": "video.deleted", "deleted": True}
    assert list(out_dir.glob("dummy-*.mp4")) == []
    assert client.get(f"/v1/videos/{job_id}").status_code == 404


def test_openai_multipart_upload(tmp_path, monkeypatch):
    monkeypatch.delenv("H3_API_KEY", raising=False)
    client, _store, _out_dir, calls = make_test_app(tmp_path, monkeypatch)

    resp = client.post(
        "/v1/videos",
        data={"prompt": "Animate this frame", "size": "544x960", "duration": "3"},
        files={"input_reference": ("start.png", TINY_PNG, "image/png")},
    )
    assert resp.status_code == 200
    done = wait_until_terminal(client, resp.json()["id"])
    assert done["status"] == "completed"
    assert calls[0]["canvas"] == "544x960 · 9:16 fast"
    assert calls[0]["duration"] == 3.0
    assert not Path(calls[0]["image_path"]).exists()


def test_queue_serialization_cancel_conflict_and_overflow(tmp_path, monkeypatch):
    monkeypatch.delenv("H3_API_KEY", raising=False)
    started = threading.Event()
    release = threading.Event()
    active_count = 0
    max_active = 0
    guard = threading.Lock()
    out_dir = tmp_path / "outputs"
    out_dir.mkdir(exist_ok=True)

    def blocking_generate(**kwargs):
        nonlocal active_count, max_active
        with guard:
            active_count += 1
            max_active = max(max_active, active_count)
        if kwargs["seed"] == 1:
            started.set()
            assert release.wait(5)
        target = out_dir / f"job-{kwargs['seed']}.mp4"
        target.write_bytes(b"mp4-data")
        with guard:
            active_count -= 1
        return types.SimpleNamespace(path=str(target)), "ok", ""

    client, _store, _out_dir, _calls = make_test_app(tmp_path, monkeypatch, generate_fn=blocking_generate, max_queued=1)

    j1 = client.post("/v1/videos", json={"prompt": "First", "seed": 1}).json()["id"]
    assert started.wait(5)
    # While job 1 runs, content download & delete return 409 Conflict.
    assert client.get(f"/v1/videos/{j1}/content").status_code == 409
    assert client.delete(f"/v1/videos/{j1}").status_code == 409

    j2_resp = client.post("/v1/videos", json={"prompt": "Second", "seed": 2})
    assert j2_resp.status_code == 200
    j2 = j2_resp.json()["id"]
    assert j2_resp.json()["queue_position"] == 1

    # Queue limit=1 should reject a third queued job with 429.
    j3_resp = client.post("/v1/videos", json={"prompt": "Third", "seed": 3})
    assert j3_resp.status_code == 429
    assert j3_resp.json()["error"]["type"] == "rate_limit_error"

    # Cancel j2 via MCP before j1 finishes.
    cancel = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "cancel_video_job", "arguments": {"job_id": j2}}},
    )
    assert cancel.status_code == 200
    cancel_payload = json.loads(cancel.json()["result"]["content"][0]["text"])
    assert cancel_payload["outcome"] == "cancelled"
    assert cancel_payload["job"]["status"] == "cancelled"

    release.set()
    assert wait_until_terminal(client, j1)["status"] == "completed"
    assert max_active == 1


def test_failed_job_and_restart_recovery(tmp_path, monkeypatch):
    monkeypatch.delenv("H3_API_KEY", raising=False)
    out_dir = tmp_path / "outputs"
    out_dir.mkdir(exist_ok=True)
    should_fail = True

    def flaky_generate(**kwargs):
        if should_fail:
            raise RuntimeError("boom on dummy GPU")
        target = out_dir / "recovered.mp4"
        target.write_bytes(b"ok")
        return types.SimpleNamespace(path=str(target)), "ok", ""

    client, _store, _out_dir, _calls = make_test_app(tmp_path, monkeypatch, generate_fn=flaky_generate)
    bad = client.post("/v1/videos", json={"prompt": "Fail once"}).json()["id"]
    failed = wait_until_terminal(client, bad)
    assert failed["status"] == "failed"
    assert "boom on dummy GPU" in failed["error"]["message"]

    should_fail = False
    good = client.post("/v1/videos", json={"prompt": "Succeed next"}).json()["id"]
    assert wait_until_terminal(client, good)["status"] == "completed"

    # Simulate an ungraceful crash with a leftover `in_progress` job on disk.
    jobs_file = out_dir / "agent_jobs.json"
    saved = json.loads(jobs_file.read_text(encoding="utf-8"))
    saved.append({"id": "vid_stale", "status": "in_progress", "prompt": "stuck", "created_at": 1})
    jobs_file.write_text(json.dumps(saved), encoding="utf-8")

    reloaded = api.VideoJobStore(generate_fn=flaky_generate, output_dir_fn=lambda: str(out_dir))
    assert reloaded.get("vid_stale")["status"] == "failed"
    assert "restarted" in reloaded.get("vid_stale")["error"]["message"].lower()
    assert reloaded.get(good)["status"] == "completed"


def test_mcp_streamable_http_flow(tmp_path, monkeypatch):
    monkeypatch.delenv("H3_API_KEY", raising=False)
    client, _store, _out_dir, _calls = make_test_app(tmp_path, monkeypatch)

    assert client.get("/mcp").status_code == 405
    assert client.delete("/mcp").status_code == 204

    init = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
    )
    assert init.status_code == 200
    assert init.headers.get("mcp-session-id")
    assert init.json()["result"]["protocolVersion"] == "2025-06-18"

    notif = client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif.status_code == 202

    tools_resp = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in tools_resp.json()["result"]["tools"]}
    assert names == {
        "get_status",
        "list_options",
        "create_video_job",
        "get_video_job",
        "list_video_jobs",
        "cancel_video_job",
        "inspect_lora",
    }

    batch = client.post(
        "/mcp",
        json=[
            {"jsonrpc": "2.0", "id": 3, "method": "ping"},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_status", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "list_options", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "inspect_lora", "arguments": {"source": "org/repo"}}},
        ],
    )
    assert batch.status_code == 200
    assert len(batch.json()) == 4
    assert batch.json()[0]["result"] == {}
    assert batch.json()[1]["result"]["structuredContent"]["ready"] is True
    assert "minimax-h3" in batch.json()[2]["result"]["structuredContent"]["models"]
    assert batch.json()[3]["result"]["structuredContent"]["files"] == ["adapter.safetensors"]

    create = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "create_video_job", "arguments": {"prompt": "Neon rain", "wait_seconds": 5}},
        },
    )
    job = create.json()["result"]["structuredContent"]
    assert job["status"] == "completed"
    assert job["content_url"].endswith(f"/v1/videos/{job['id']}/content")

    listed = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "list_video_jobs", "arguments": {"limit": 5}}},
    )
    assert listed.json()["result"]["structuredContent"]["jobs"][0]["id"] == job["id"]

    # Protocol & tool error shapes
    assert client.post("/mcp", content=b"{bad", headers={"content-type": "application/json"}).json()["error"]["code"] == -32700
    assert client.post("/mcp", json={"jsonrpc": "2.0", "id": 10, "method": "nope"}).json()["error"]["code"] == -32601
    assert client.post("/mcp", json={"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "nope"}}).json()["error"]["code"] == -32602
    bad_tool = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "create_video_job", "arguments": {"prompt": "   "}}},
    )
    assert bad_tool.json()["result"]["isError"] is True


def test_bearer_auth_protects_all_agent_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("H3_API_KEY", "super-secret-token")
    client, _store, _out_dir, _calls = make_test_app(tmp_path, monkeypatch)
    good = {"Authorization": "Bearer super-secret-token"}
    bad = {"Authorization": "Bearer wrong-token"}

    for method, url, kwargs in [
        ("GET", "/v1/models", {}),
        ("POST", "/v1/videos", {"json": {"prompt": "x"}}),
        ("GET", "/v1/videos", {}),
        ("GET", "/v1/videos/vid_missing", {}),
        ("GET", "/v1/videos/vid_missing/content", {}),
        ("DELETE", "/v1/videos/vid_missing", {}),
        ("POST", "/mcp", {"json": {"jsonrpc": "2.0", "id": 1, "method": "ping"}}),
        ("GET", "/mcp", {}),
        ("DELETE", "/mcp", {}),
    ]:
        r_unauth = client.request(method, url, **kwargs)
        assert r_unauth.status_code == 401
        assert r_unauth.headers["www-authenticate"] == "Bearer"
        assert r_unauth.json()["error"]["type"] == "authentication_error"
        r_wrong = client.request(method, url, headers=bad, **kwargs)
        assert r_wrong.status_code == 401

    assert client.get("/v1/models", headers=good).status_code == 200
    assert client.post("/mcp", headers=good, json={"jsonrpc": "2.0", "id": 1, "method": "ping"}).status_code == 200


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/a.png",
        "http://localhost/a.png",
        "http://127.0.0.1/a.png",
        "http://10.0.0.1/a.png",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/a.png",
        "http://[::ffff:127.0.0.1]/a.png",
        "https://user:pass@example.com/a.png",
    ],
)
def test_ssrf_blocks_non_public_and_bad_schemes(url):
    with pytest.raises(ValueError):
        api.validate_remote_url(url, allow_private=False)


def test_validation_and_path_confinement(tmp_path, monkeypatch):
    monkeypatch.delenv("H3_API_KEY", raising=False)
    client, store, out_dir, _calls = make_test_app(tmp_path, monkeypatch)

    bad_cases = [
        {"prompt": ""},
        {"prompt": "ok", "model": "unknown-model"},
        {"prompt": "ok", "steps": 6.5},
        {"prompt": "ok", "steps": True},
        {"prompt": "ok", "duration": 99},
        {"prompt": "ok", "image_url": "/etc/passwd"},
        {"prompt": "ok", "mode": "reference", "image_url": TINY_PNG_URI},
        {"prompt": "ok", "mode": "basic", "reference_images": [TINY_PNG_URI]},
        {"prompt": "ok", "custom_loras": "{}"},
    ]
    for payload in bad_cases:
        resp = client.post("/v1/videos", json=payload)
        assert resp.status_code == 400, payload
        assert "error" in resp.json()

    bad_json = client.post("/v1/videos", content=b"{invalid", headers={"content-type": "application/json"})
    assert bad_json.status_code == 400
    assert "error" in bad_json.json()

    # Path confinement: escaping OUTPUT_DIR must never be served.
    secret = tmp_path / "secret.mp4"
    secret.write_bytes(b"nope")
    store._jobs["vid_escape"] = api.VideoJob(
        id="vid_escape",
        model="minimax-h3",
        prompt="x",
        canvas="960x544 · 16:9 fast",
        size="960x544",
        duration=5,
        steps=6,
        seed=42,
        lora="",
        upsample=False,
        mode="basic",
        custom_loras="[]",
        created_at=1,
        status="completed",
        filename="../secret.mp4",
    )
    state, path = store.resolve_video_file("vid_escape")
    assert (state, path) == ("missing_file", None)
    assert out_dir.exists()


def test_app_wires_agent_api_cleanly():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"), filename=str(app_path))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "register_agent_api"
    ]
    assert len(calls) == 1


def _dummy_request(host: str, scheme: str = "http", extra_headers: dict[str, str] | None = None):
    headers = {"host": host}
    if extra_headers:
        headers.update({k.lower(): v for k, v in extra_headers.items()})
    return types.SimpleNamespace(
        headers=headers,
        url=types.SimpleNamespace(scheme=scheme),
        base_url=f"{scheme}://{host}/",
    )


def test_public_base_url_handles_proxies_and_gradio_share(monkeypatch):
    monkeypatch.delenv("H3_PUBLIC_BASE_URL", raising=False)
    share = lambda: "https://live123.gradio.live/"

    # X-Forwarded-Host + X-Forwarded-Proto
    req_xf = _dummy_request("127.0.0.1:7860", extra_headers={"x-forwarded-host": "video.example.com", "x-forwarded-proto": "https"})
    assert api._public_base_url(req_xf, share_url_fn=share) == "https://video.example.com"

    # *.gradio.live always upgrades to https even if forwarded proto is http
    req_gradio = _dummy_request("127.0.0.1:7860", extra_headers={"x-forwarded-host": "abc99.gradio.live", "x-forwarded-proto": "http"})
    assert api._public_base_url(req_gradio, share_url_fn=share) == "https://abc99.gradio.live"
    assert api._public_base_url(_dummy_request("abc99.gradio.live")) == "https://abc99.gradio.live"

    # frpc rewriting Host to loopback falls back to app.share_url
    assert api._public_base_url(_dummy_request("127.0.0.1:7860"), share_url_fn=share) == "https://live123.gradio.live"

    # Custom non-loopback domain must NOT be overridden by share_url
    assert api._public_base_url(_dummy_request("gpu.example.com", scheme="https"), share_url_fn=share) == "https://gpu.example.com"

    # Malicious forwarded host headers are ignored
    req_bad = _dummy_request("127.0.0.1:7860", extra_headers={"x-forwarded-host": "evil.com@good.com"})
    assert api._public_base_url(req_bad, share_url_fn=share) == "https://live123.gradio.live"

    # Explicit H3_PUBLIC_BASE_URL wins over everything
    monkeypatch.setenv("H3_PUBLIC_BASE_URL", "https://override.example.com/")
    assert api._public_base_url(req_xf, share_url_fn=share) == "https://override.example.com"


def test_log_buffer_redaction_and_live_logs_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("H3_API_KEY", "my-super-api-secret")
    monkeypatch.setenv("HF_TOKEN", "hf_testtokenvalue1234567890")
    monkeypatch.setenv("H3_PUBLIC_LOGS", "1")
    buf = api.LogBuffer(max_lines=60)
    e1 = buf.add("\x1b[32m[gen]\x1b[0m conditioning ok Bearer my-super-api-secret hf_testtokenvalue1234567890")
    assert e1["source"] == "gen"
    assert e1["level"] == "info"
    assert "\x1b" not in e1["message"]
    assert "my-super-api-secret" not in e1["message"]
    assert "hf_testtokenvalue1234567890" not in e1["message"]
    assert "[REDACTED]" in e1["message"]

    e2 = buf.add("[auth] H3_API_KEY is unset; open without auth")
    assert e2["level"] == "warn"
    e3 = buf.add("[gen] RuntimeError: boom")
    assert e3["level"] == "error"

    lines, next_seq, total = buf.since(since_seq=e1["seq"])
    assert [l["seq"] for l in lines] == [e2["seq"], e3["seq"]]
    assert next_seq == e3["seq"]
    assert total == 3

    client, _store, _out_dir, _calls = make_test_app(tmp_path, monkeypatch)
    initial = client.get("/logs?since=0")
    assert initial.status_code == 200
    body = initial.json()
    assert body["ready"] is True
    assert body["queue"]["queued"] == 0
    cursor = body["next_since"]

    job_id = client.post(
        "/v1/videos",
        headers={"Authorization": "Bearer my-super-api-secret"},
        json={"prompt": "Sunrise over misty hills"},
    ).json()["id"]
    wait_until_terminal(client, job_id, headers={"Authorization": "Bearer my-super-api-secret"})

    delta = client.get(f"/logs?since={cursor}").json()["lines"]
    joined = "\n".join(line["message"] for line in delta)
    assert f"queued {job_id}" in joined
    assert f"started {job_id}" in joined
    assert f"completed {job_id}" in joined

    monkeypatch.setenv("H3_PUBLIC_LOGS", "0")
    assert client.get("/logs").status_code == 401
    assert client.get("/logs", headers={"Authorization": "Bearer my-super-api-secret"}).status_code == 200

