"""MCP (Streamable HTTP) and OpenAI-compatible `/v1/videos` API for MiniMax-H3 Studio.

Mounts directly on the `gradio.Server` (FastAPI) instance so the human Studio UI,
MCP endpoint (`/mcp`), and OpenAI-compatible Video API (`/v1/videos`) share one
port, one `_MODEL_LOCK`-safe generation queue, and optional `H3_API_KEY` Bearer auth.
"""

from __future__ import annotations

import base64
import binascii
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hmac
import ipaddress
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urljoin, urlparse
import urllib.request
import uuid

from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

MCP_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
MAX_MEDIA_BYTES = 128 * 1024 * 1024
MAX_REDIRECTS = 5
MAX_REMOTE_TIMEOUT_S = 30.0
MAX_WAIT_SECONDS = 300.0
_TRUTHY = frozenset({"1", "t", "true", "yes", "on"})
_FALSY = frozenset({"0", "f", "false", "no", "off"})

_MIME_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
    "video/x-msvideo": ".avi",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/flac": ".flac",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/mp4": ".m4a",
    "audio/aac": ".aac",
}

_DATA_URI_RE = re.compile(r"^data:([^;,]+)?(?:;base64)?,(.*)$", re.DOTALL | re.IGNORECASE)
_SIZE_RE = re.compile(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$")
_HOST_HEADER_RE = re.compile(r"^[A-Za-z0-9._\-\[\]:]+$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_LOG_TAG_RE = re.compile(r"^\[([a-zA-Z0-9_.-]+)\]\s*(.*)$")
_SECRET_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")


def _redact_log_text(text: str) -> str:
    cleaned = _ANSI_RE.sub("", text)
    api_key = os.environ.get("H3_API_KEY", "").strip()
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        cleaned = cleaned.replace(hf_token, "[REDACTED]")
    cleaned = _SECRET_BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _HF_TOKEN_RE.sub("hf_[REDACTED]", cleaned)
    return cleaned


def _infer_log_meta(message: str, default_level: str = "info", default_source: str = "server") -> tuple[str, str, str]:
    source = default_source
    body = message
    match = _LOG_TAG_RE.match(message)
    if match:
        source = match.group(1).lower()
        body = match.group(2)
    level = default_level
    lowered = body.lower()
    if default_source == "stderr" and any(
        tok in lowered
        for tok in (
            "futurewarning:",
            "userwarning:",
            "warn_once(",
            "deprecate(",
        )
    ):
        level = "warn"
    elif default_source == "stderr" and (
        "%|" in body
        or "it/s]" in lowered
        or "s/it]" in lowered
        or any(
            tok in lowered
            for tok in (
                "modular diffusers is currently",
                "component was not created using",
                "modularpipeline.update_components:",
                "downloading bytes:",
                "reconstructing (",
                "download complete:",
                "reconstruction complete:",
                "fetching ",
            )
        )
    ):
        level = "info"
    elif level != "error" and any(tok in lowered for tok in ("traceback", "failed", "error:", "exception", "runtimeerror", "valueerror", "cuda out of memory")):
        level = "error"
    elif level == "info" and any(tok in lowered for tok in ("warn", "is unset", "open without auth", "disabled", "retry", "restarted", "cancelled", "fallback")):
        level = "warn"
    return source, level, body


class LogBuffer:
    """Thread-safe ring buffer capturing structured server events and optional stdout/stderr lines."""

    def __init__(self, max_lines: int = 400) -> None:
        self._max_lines = max(50, int(max_lines))
        self._lock = threading.Lock()
        self._entries: deque[dict[str, Any]] = deque(maxlen=self._max_lines)
        self._next_seq = 1
        self._installed_streams = False
        self._tls = threading.local()

    def add(self, message: str, *, level: str = "info", source: str = "server") -> dict[str, Any] | None:
        text = _redact_log_text(str(message)).rstrip("\r\n")
        if not text.strip():
            return None
        inferred_source, inferred_level, body = _infer_log_meta(text, default_level=level, default_source=source)
        now = datetime.now(timezone.utc)
        entry = {
            "seq": 0,
            "ts": now.isoformat().replace("+00:00", "Z"),
            "level": inferred_level,
            "source": inferred_source,
            "message": body,
        }
        with self._lock:
            entry["seq"] = self._next_seq
            self._next_seq += 1
            self._entries.append(entry)
        return entry

    def since(self, since_seq: int = 0, limit: int = 200) -> tuple[list[dict[str, Any]], int, int]:
        clamped = max(1, min(int(limit), self._max_lines))
        with self._lock:
            entries = [e for e in self._entries if e["seq"] > since_seq]
            if len(entries) > clamped:
                entries = entries[-clamped:]
            next_seq = self._next_seq - 1
            total = len(self._entries)
        return entries, next_seq, total

    def clear(self) -> int:
        with self._lock:
            self._entries.clear()
            return self._next_seq - 1

    def install_stream_tee(self) -> None:
        if self._installed_streams:
            return
        buf = self

        class _TeeStream:
            def __init__(self, wrapped: Any, default_level: str, default_source: str) -> None:
                self._wrapped = wrapped
                self._default_level = default_level
                self._default_source = default_source
                self._partial = ""
                self._stream_lock = threading.Lock()

            def write(self, data: str) -> int:
                written = self._wrapped.write(data)
                if getattr(buf._tls, "in_tee", False) or not isinstance(data, str) or not data:
                    return written
                buf._tls.in_tee = True
                try:
                    with self._stream_lock:
                        combined = self._partial + data.replace("\r\n", "\n").replace("\r", "\n")
                        lines = combined.split("\n")
                        self._partial = lines.pop()
                    for line in lines:
                        if line.strip():
                            buf.add(line, level=self._default_level, source=self._default_source)
                finally:
                    buf._tls.in_tee = False
                return written

            def flush(self) -> None:
                if getattr(buf._tls, "in_tee", False):
                    return self._wrapped.flush()
                buf._tls.in_tee = True
                try:
                    with self._stream_lock:
                        leftover = self._partial
                        self._partial = ""
                    if leftover.strip():
                        buf.add(leftover, level=self._default_level, source=self._default_source)
                finally:
                    buf._tls.in_tee = False
                return self._wrapped.flush()

            def isatty(self) -> bool:
                return bool(getattr(self._wrapped, "isatty", lambda: False)())

            def fileno(self) -> int:
                return self._wrapped.fileno()

            def __getattr__(self, name: str) -> Any:
                return getattr(self._wrapped, name)

        if not getattr(sys.stdout, "_h3_tee_installed", False):
            tee_out = _TeeStream(sys.stdout, "info", "server")
            tee_out._h3_tee_installed = True
            sys.stdout = tee_out
        if not getattr(sys.stderr, "_h3_tee_installed", False):
            tee_err = _TeeStream(sys.stderr, "error", "stderr")
            tee_err._h3_tee_installed = True
            sys.stderr = tee_err
        self._installed_streams = True


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in _TRUTHY:
        return True
    if val in _FALSY:
        return False
    return default


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


LOG_BUFFER = LogBuffer(max_lines=_env_int("H3_LOG_BUFFER_LINES", 400, minimum=50))


def _is_public_ip(ip_text: str) -> bool:
    addr = ipaddress.ip_address(ip_text)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return not (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_remote_url(url: str, *, allow_private: bool = False) -> str:
    """Validate an external HTTP(S) media URL against SSRF rules."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Remote media URLs must use http:// or https://")
    if not parsed.hostname:
        raise ValueError("Remote media URL is missing a hostname")
    if parsed.username or parsed.password:
        raise ValueError("Remote media URLs must not embed credentials")
    if allow_private:
        return url

    host = parsed.hostname.strip().lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".localhost"):
        raise ValueError("Remote media URL host is not allowed")

    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if not _is_public_ip(str(literal_ip)):
            raise ValueError("Remote media URL resolves to a non-public IP address")
        return url

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError as error:
        raise ValueError(f"Could not resolve remote media host '{host}': {error}") from error

    if not infos:
        raise ValueError(f"Remote media host '{host}' did not resolve to any address")
    for info in infos:
        sockaddr = info[4]
        if not sockaddr or not _is_public_ip(sockaddr[0]):
            raise ValueError("Remote media URL resolves to a non-public IP address")
    return url


def _suffix_from_hint(content_type: str | None, url_or_name: str = "", default_ext: str = ".bin") -> str:
    if content_type:
        mime = content_type.split(";", 1)[0].strip().lower()
        if mime in _MIME_TO_EXT:
            return _MIME_TO_EXT[mime]
        guessed = mimetypes.guess_extension(mime)
        if guessed:
            return guessed
    if url_or_name:
        ext = Path(urlparse(url_or_name).path).suffix.lower()
        if ext and len(ext) <= 8:
            return ext
    return default_ext


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _download_remote_media(url: str, *, default_ext: str = ".bin", max_bytes: int = MAX_MEDIA_BYTES) -> str:
    """Download an HTTP(S) media URL into a temp file with SSRF, redirect, and size checks."""
    if not _env_flag("H3_ALLOW_REMOTE_MEDIA_URLS", True):
        raise ValueError("Remote media URL downloads are disabled on this server (H3_ALLOW_REMOTE_MEDIA_URLS=0)")
    allow_private = _env_flag("H3_ALLOW_PRIVATE_MEDIA_URLS", False)
    opener = urllib.request.build_opener(_NoRedirectHandler)
    current = url

    for _ in range(MAX_REDIRECTS + 1):
        validate_remote_url(current, allow_private=allow_private)
        req = urllib.request.Request(current, headers={"User-Agent": "MiniMax-H3-Studio/1.0"})
        try:
            resp = opener.open(req, timeout=MAX_REMOTE_TIMEOUT_S)
        except urllib.error.HTTPError as error:
            if error.code in (301, 302, 303, 307, 308):
                location = error.headers.get("Location")
                error.close()
                if not location:
                    raise ValueError("Remote media URL returned a redirect without Location header") from error
                current = urljoin(current, location)
                continue
            code = error.code
            error.close()
            raise ValueError(f"Failed to download media URL (HTTP {code})") from error

        with resp:
            content_length = resp.headers.get("Content-Length")
            if content_length:
                try:
                    if int(content_length) > max_bytes:
                        raise ValueError(f"Remote media exceeds {max_bytes // (1024 * 1024)} MiB limit")
                except ValueError as err:
                    if "exceeds" in str(err):
                        raise
            suffix = _suffix_from_hint(resp.headers.get("Content-Type"), current, default_ext)
            fd, temp_path = tempfile.mkstemp(prefix="h3-agent-media-", suffix=suffix)
            total = 0
            try:
                with os.fdopen(fd, "wb") as handle:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError(f"Remote media exceeds {max_bytes // (1024 * 1024)} MiB limit")
                        handle.write(chunk)
                if total == 0:
                    raise ValueError("Remote media URL returned an empty file")
                return temp_path
            except Exception:
                try:
                    os.unlink(temp_path)
                except FileNotFoundError:
                    pass
                raise

    raise ValueError("Remote media URL exceeded maximum redirect count")


def _write_data_uri(value: str, *, default_ext: str = ".bin", max_bytes: int = MAX_MEDIA_BYTES) -> str:
    match = _DATA_URI_RE.match(value)
    if not match:
        raise ValueError("Invalid data URI format")
    mime, payload = match.group(1), match.group(2)
    header = value.split(",", 1)[0].lower()
    if ";base64" not in header:
        raise ValueError("Only base64 data URIs are supported for media inputs")
    compact = "".join(payload.split())
    estimated_bytes = (len(compact) * 3) // 4
    if estimated_bytes > max_bytes + 4:
        raise ValueError(f"Decoded media exceeds {max_bytes // (1024 * 1024)} MiB limit")
    try:
        raw = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("Invalid base64 payload in media data URI") from error
    if len(raw) > max_bytes:
        raise ValueError(f"Decoded media exceeds {max_bytes // (1024 * 1024)} MiB limit")
    if not raw:
        raise ValueError("Decoded media data URI is empty")
    suffix = _suffix_from_hint(mime, default_ext=default_ext)
    fd, temp_path = tempfile.mkstemp(prefix="h3-agent-media-", suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
        return temp_path
    except Exception:
        try:
            os.unlink(temp_path)
        except FileNotFoundError:
            pass
        raise


def _materialize_media_input(value: Any, *, default_ext: str = ".bin") -> str | None:
    """Turn a remote URL or base64 data URI into a temp file path (cleaned up after the job)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Media inputs must be http(s) URLs, base64 data URIs, or multipart file uploads")
    text = value.strip()
    if not text:
        return None
    lowered = text.lower()
    if lowered.startswith("data:"):
        return _write_data_uri(text, default_ext=default_ext)
    if lowered.startswith(("http://", "https://")):
        return _download_remote_media(text, default_ext=default_ext)
    raise ValueError("Local server paths are not accepted over the API; pass an http(s) URL, base64 data URI, or upload")


def _cleanup_paths(paths: list[str]) -> None:
    for path in paths:
        try:
            os.unlink(path)
        except OSError:
            pass


def _resolve_canvas(
    canvases: Mapping[str, tuple[int, int]],
    default_canvas: str,
    *,
    canvas: str | None = None,
    size: str | None = None,
) -> str:
    """Accept an exact canvas label or a `WxH` string (matching nearest aspect ratio, smaller canvas on ties)."""
    if canvas is not None and str(canvas).strip():
        label = str(canvas).strip()
        if label in canvases:
            return label
        size = label

    if size is None or not str(size).strip():
        return default_canvas

    match = _SIZE_RE.match(str(size))
    if not match:
        raise ValueError(
            f"Unsupported canvas/size '{size}'. Pass a label from list_options (or WxH such as '960x544')."
        )
    req_w, req_h = int(match.group(1)), int(match.group(2))
    if req_w <= 0 or req_h <= 0:
        raise ValueError("Video size dimensions must be positive")

    for label, (h, w) in canvases.items():
        if w == req_w and h == req_h:
            return label

    target_ratio = req_w / req_h
    return min(
        canvases.items(),
        key=lambda item: (abs((item[1][1] / item[1][0]) - target_ratio), item[1][0] * item[1][1]),
    )[0]


def _clean_host_header(value: str | None) -> str:
    if not value:
        return ""
    candidate = value.split(",", 1)[0].strip()
    if not candidate or "/" in candidate or "@" in candidate or any(ch.isspace() for ch in candidate):
        return ""
    return candidate if _HOST_HEADER_RE.match(candidate) else ""


def _host_without_port(host_header: str) -> str:
    if host_header.startswith("["):
        end = host_header.find("]")
        return host_header[1:end].lower() if end != -1 else host_header.lower()
    return host_header.split(":", 1)[0].lower()


def _public_base_url(request: Request, share_url_fn: Callable[[], str | None] | None = None) -> str:
    configured = os.environ.get("H3_PUBLIC_BASE_URL", "").strip().rstrip("/")
    if configured:
        return configured

    xf_host = _clean_host_header(request.headers.get("x-forwarded-host"))
    if xf_host:
        raw_proto = (request.headers.get("x-forwarded-proto") or "").split(",", 1)[0].strip().lower()
        proto = raw_proto if raw_proto in ("http", "https") else request.url.scheme
        if _host_without_port(xf_host).endswith(".gradio.live"):
            proto = "https"
        return f"{proto}://{xf_host}"

    host = _clean_host_header(request.headers.get("host"))
    if host and _host_without_port(host).endswith(".gradio.live"):
        return f"https://{host}"

    if share_url_fn is not None:
        share_url = (share_url_fn() or "").strip().rstrip("/")
        if share_url and (not host or _host_without_port(host) in _LOOPBACK_HOSTS):
            return share_url

    return str(request.base_url).rstrip("/")


def _verify_auth(request: Request) -> bool:
    api_key = os.environ.get("H3_API_KEY", "").strip()
    if not api_key:
        return True
    auth = request.headers.get("authorization", "")
    parts = auth.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    return hmac.compare_digest(parts[1].strip(), api_key)


def _auth_error(request: Request) -> JSONResponse | None:
    if _verify_auth(request):
        return None
    return JSONResponse(
        status_code=401,
        content={"error": {"message": "Invalid or missing Bearer API key.", "type": "authentication_error"}},
        headers={"WWW-Authenticate": "Bearer"},
    )


def _extract_result_path(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, Mapping):
        path = result.get("path")
        if isinstance(path, str) and path:
            return path
    path = getattr(result, "path", None)
    if isinstance(path, str) and path:
        return path
    raise RuntimeError("Generation returned no output video path")


@dataclass
class VideoJob:
    id: str
    model: str
    prompt: str
    canvas: str
    size: str
    duration: float
    steps: int
    seed: int
    lora: str
    upsample: bool
    mode: str
    custom_loras: str
    created_at: int
    status: str = "queued"
    progress: int = 0
    started_at: int | None = None
    completed_at: int | None = None
    filename: str | None = None
    report: str | None = None
    refined_prompt: str | None = None
    error: str | None = None
    input_summary: dict[str, Any] = field(default_factory=dict)
    _kwargs: dict[str, Any] = field(default_factory=dict, repr=False)
    _temp_paths: list[str] = field(default_factory=list, repr=False)

    def to_dict(self, *, base_url: str = "", queue_position: int | None = None) -> dict[str, Any]:
        content_url = f"{base_url}/v1/videos/{self.id}/content" if base_url else f"/v1/videos/{self.id}/content"
        seconds_str = str(int(self.duration)) if float(self.duration).is_integer() else f"{self.duration:g}"
        payload: dict[str, Any] = {
            "id": self.id,
            "object": "video",
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "model": self.model,
            "status": self.status,
            "progress": self.progress,
            "seconds": seconds_str,
            "size": self.size,
            "canvas": self.canvas,
            "prompt": self.prompt,
            "mode": self.mode,
            "lora": self.lora or "default",
            "steps": self.steps,
            "seed": self.seed,
            "upsample": self.upsample,
            "queue_position": queue_position,
            "content_url": content_url if self.status == "completed" else None,
            "report": self.report,
            "refined_prompt": self.refined_prompt,
            "error": {"message": self.error, "type": "generation_error"} if self.error else None,
        }
        if self.input_summary:
            payload["inputs"] = dict(self.input_summary)
        return payload

    def to_persisted(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model": self.model,
            "prompt": self.prompt,
            "canvas": self.canvas,
            "size": self.size,
            "duration": self.duration,
            "steps": self.steps,
            "seed": self.seed,
            "lora": self.lora,
            "upsample": self.upsample,
            "mode": self.mode,
            "custom_loras": self.custom_loras,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "status": self.status,
            "progress": self.progress,
            "filename": self.filename,
            "report": self.report,
            "refined_prompt": self.refined_prompt,
            "error": self.error,
            "input_summary": self.input_summary,
        }

    @classmethod
    def from_persisted(cls, data: Mapping[str, Any]) -> VideoJob:
        status = str(data.get("status", "failed"))
        error = data.get("error")
        completed_at = data.get("completed_at")
        progress = int(data.get("progress", 0))
        if status not in TERMINAL_STATUSES:
            status = "failed"
            error = "Server restarted before job completed."
            completed_at = completed_at or int(time.time())
            progress = 0
        return cls(
            id=str(data["id"]),
            model=str(data.get("model", "minimax-h3")),
            prompt=str(data.get("prompt", "")),
            canvas=str(data.get("canvas", "")),
            size=str(data.get("size", "")),
            duration=float(data.get("duration", 5)),
            steps=int(data.get("steps", 6)),
            seed=int(data.get("seed", 42)),
            lora=str(data.get("lora", "")),
            upsample=bool(data.get("upsample", False)),
            mode=str(data.get("mode", "basic")),
            custom_loras=str(data.get("custom_loras", "[]")),
            created_at=int(data.get("created_at", 0)),
            started_at=data.get("started_at"),
            completed_at=completed_at,
            status=status,
            progress=progress,
            filename=data.get("filename"),
            report=data.get("report"),
            refined_prompt=data.get("refined_prompt"),
            error=error,
            input_summary=dict(data.get("input_summary") or {}),
        )


class VideoJobStore:
    """Single-worker FIFO job queue backed by `agent_jobs.json` inside `OUTPUT_DIR`."""

    def __init__(
        self,
        *,
        generate_fn: Callable[..., Any],
        output_dir_fn: Callable[[], str],
        max_queued: int | None = None,
        history_limit: int | None = None,
        log_buffer: LogBuffer | None = None,
    ) -> None:
        self._generate_fn = generate_fn
        self._output_dir_fn = output_dir_fn
        self._max_queued = max_queued if max_queued is not None else _env_int("H3_MAX_QUEUED_JOBS", 16)
        self._history_limit = history_limit if history_limit is not None else _env_int("H3_JOB_HISTORY_LIMIT", 100)
        self._log_buffer = log_buffer
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._jobs: dict[str, VideoJob] = {}
        self._queue: deque[str] = deque()
        self._active_job_id: str | None = None
        self._worker: threading.Thread | None = None
        self._load_persisted()

    def _log(self, message: str, *, level: str = "info") -> None:
        if self._log_buffer is not None:
            self._log_buffer.add(message, level=level, source="agent")

    def _history_path(self) -> Path:
        return Path(self._output_dir_fn()).resolve() / "agent_jobs.json"

    def _load_persisted(self) -> None:
        path = self._history_path()
        if not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, list):
            return
        dirty = False
        for item in raw:
            if not isinstance(item, Mapping) or "id" not in item:
                continue
            if item.get("status") not in TERMINAL_STATUSES:
                dirty = True
            try:
                job = VideoJob.from_persisted(item)
            except Exception:
                continue
            self._jobs[job.id] = job
        if dirty:
            self._persist_locked()

    def _persist_locked(self) -> None:
        path = self._history_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(self._jobs.values(), key=lambda j: j.created_at)
        payload = json.dumps([j.to_persisted() for j in ordered], indent=2)
        fd, tmp = tempfile.mkstemp(prefix=".agent-jobs-", suffix=".json", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def _prune_locked(self) -> None:
        if len(self._jobs) <= self._history_limit:
            return
        terminal = sorted(
            (j for j in self._jobs.values() if j.status in TERMINAL_STATUSES),
            key=lambda j: j.created_at,
        )
        excess = len(self._jobs) - self._history_limit
        for job in terminal[:excess]:
            self._jobs.pop(job.id, None)

    def _ensure_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run_loop, name="h3-agent-worker", daemon=True)
        self._worker.start()

    def _queue_position_locked(self, job_id: str) -> int | None:
        try:
            return self._queue.index(job_id) + 1
        except ValueError:
            return None

    def enqueue(self, job: VideoJob) -> dict[str, Any]:
        with self._cv:
            if len(self._queue) >= self._max_queued:
                _cleanup_paths(job._temp_paths)
                job._temp_paths = []
                raise OverflowError(f"Job queue is full ({self._max_queued} queued). Wait or cancel a queued job.")
            self._jobs[job.id] = job
            self._queue.append(job.id)
            self._prune_locked()
            self._persist_locked()
            pos = len(self._queue)
            self._ensure_worker_locked()
            self._cv.notify_all()
            payload = job.to_dict(queue_position=pos)
        self._log(
            f"queued {job.id} · mode={job.mode} · {job.size} · {job.duration:g}s · "
            f"{job.steps} steps · lora={job.lora or 'default'} · pos={pos}"
        )
        return payload

    def _run_loop(self) -> None:
        while True:
            with self._cv:
                while not self._queue:
                    self._cv.wait()
                job_id = self._queue.popleft()
                job = self._jobs.get(job_id)
                if job is None or job.status != "queued":
                    continue
                job.status = "in_progress"
                job.started_at = int(time.time())
                job.progress = 10
                self._active_job_id = job_id
                kwargs = dict(job._kwargs)
                temp_paths = list(job._temp_paths)
                self._persist_locked()
                self._cv.notify_all()

            run_started = time.monotonic()
            self._log(f"started {job_id} · {job.size} · {job.duration:g}s · {job.steps} steps")
            try:
                result = self._generate_fn(**kwargs)
                if not isinstance(result, tuple) or len(result) < 2:
                    raise RuntimeError("Generation returned an unexpected result format")
                video_obj, report = result[0], result[1]
                refined = result[2] if len(result) > 2 else ""
                video_path = Path(_extract_result_path(video_obj)).resolve()
                output_dir = Path(self._output_dir_fn()).resolve()
                output_dir.mkdir(parents=True, exist_ok=True)
                if video_path.parent != output_dir:
                    target = output_dir / f"{job_id}.mp4"
                    target.write_bytes(video_path.read_bytes())
                    filename = target.name
                else:
                    filename = video_path.name
                with self._cv:
                    job.status = "completed"
                    job.progress = 100
                    job.completed_at = int(time.time())
                    job.filename = filename
                    job.report = str(report) if report is not None else ""
                    job.refined_prompt = str(refined) if refined else ""
                    job.error = None
                    job._kwargs = {}
                    job._temp_paths = []
                    self._active_job_id = None
                    self._persist_locked()
                    self._cv.notify_all()
                self._log(f"completed {job_id} in {time.monotonic() - run_started:.1f}s · file={filename}")
            except Exception as error:
                with self._cv:
                    job.status = "failed"
                    job.progress = 0
                    job.completed_at = int(time.time())
                    job.error = f"{type(error).__name__}: {error}"
                    job._kwargs = {}
                    job._temp_paths = []
                    self._active_job_id = None
                    self._persist_locked()
                    self._cv.notify_all()
                self._log(f"failed {job_id} in {time.monotonic() - run_started:.1f}s · {type(error).__name__}: {error}", level="error")
            finally:
                _cleanup_paths(temp_paths)

    def get(self, job_id: str, *, base_url: str = "") -> dict[str, Any] | None:
        with self._cv:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return job.to_dict(base_url=base_url, queue_position=self._queue_position_locked(job_id))

    def wait_for(self, job_id: str, timeout: float, *, base_url: str = "") -> dict[str, Any] | None:
        deadline = time.monotonic() + min(max(0.0, float(timeout)), MAX_WAIT_SECONDS)
        with self._cv:
            while True:
                job = self._jobs.get(job_id)
                if job is None:
                    return None
                if job.status in TERMINAL_STATUSES:
                    return job.to_dict(base_url=base_url, queue_position=None)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return job.to_dict(base_url=base_url, queue_position=self._queue_position_locked(job_id))
                self._cv.wait(timeout=remaining)

    def list(self, *, limit: int = 20, order: str = "desc", base_url: str = "") -> list[dict[str, Any]]:
        clamped = max(1, min(int(limit), 100))
        reverse = order.lower() != "asc"
        with self._cv:
            items = sorted(self._jobs.values(), key=lambda j: (j.created_at, j.id), reverse=reverse)
            return [
                j.to_dict(base_url=base_url, queue_position=self._queue_position_locked(j.id))
                for j in items[:clamped]
            ]

    def list_page(self, *, limit: int = 20, order: str = "desc", base_url: str = "") -> tuple[list[dict[str, Any]], bool]:
        clamped = max(1, min(int(limit), 100))
        reverse = order.lower() != "asc"
        with self._cv:
            items = sorted(self._jobs.values(), key=lambda j: (j.created_at, j.id), reverse=reverse)
            has_more = len(items) > clamped
            data = [
                j.to_dict(base_url=base_url, queue_position=self._queue_position_locked(j.id))
                for j in items[:clamped]
            ]
            return data, has_more

    def summary(self) -> dict[str, Any]:
        with self._cv:
            return {
                "queued": len(self._queue),
                "active_job_id": self._active_job_id,
                "max_queued": self._max_queued,
                "total_jobs": len(self._jobs),
            }

    def cancel(self, job_id: str, *, base_url: str = "") -> tuple[str, dict[str, Any] | None]:
        """Cancel a queued job. Returns `(outcome, payload)` where outcome is `cancelled|not_found|running|terminal`."""
        temp_paths: list[str] = []
        with self._cv:
            job = self._jobs.get(job_id)
            if job is None:
                return "not_found", None
            if job.status == "in_progress":
                return "running", job.to_dict(base_url=base_url)
            if job.status in TERMINAL_STATUSES:
                return "terminal", job.to_dict(base_url=base_url)
            try:
                self._queue.remove(job_id)
            except ValueError:
                pass
            job.status = "cancelled"
            job.progress = 0
            job.completed_at = int(time.time())
            job.error = "Cancelled before GPU execution started."
            temp_paths = list(job._temp_paths)
            job._temp_paths = []
            job._kwargs = {}
            self._persist_locked()
            self._cv.notify_all()
            payload = job.to_dict(base_url=base_url)
        _cleanup_paths(temp_paths)
        self._log(f"cancelled {job_id}", level="warn")
        return "cancelled", payload

    def delete(self, job_id: str) -> tuple[str, dict[str, Any] | None]:
        """Cancel a queued job, reject running jobs, or delete a finished job and its MP4 file."""
        temp_paths: list[str] = []
        file_to_remove: Path | None = None
        with self._cv:
            job = self._jobs.get(job_id)
            if job is None:
                return "not_found", None
            if job.status == "in_progress":
                return "running", None
            if job.status == "queued":
                try:
                    self._queue.remove(job_id)
                except ValueError:
                    pass
                temp_paths = list(job._temp_paths)
                job._temp_paths = []
                job._kwargs = {}
            elif job.filename:
                output_dir = Path(self._output_dir_fn()).resolve()
                candidate = (output_dir / job.filename).resolve()
                if candidate.parent == output_dir and candidate.is_file():
                    file_to_remove = candidate
            self._jobs.pop(job_id, None)
            self._persist_locked()
            self._cv.notify_all()
        _cleanup_paths(temp_paths)
        if file_to_remove is not None:
            try:
                file_to_remove.unlink()
            except OSError:
                pass
        self._log(f"deleted {job_id}")
        return "deleted", {"id": job_id, "object": "video.deleted", "deleted": True}

    def resolve_video_file(self, job_id: str) -> tuple[str, Path | None]:
        """Return `(status_or_missing, confined_mp4_path)` for `/v1/videos/{id}/content`."""
        with self._cv:
            job = self._jobs.get(job_id)
            if job is None:
                return "not_found", None
            if job.status != "completed":
                return job.status, None
            filename = job.filename
        if not filename:
            return "missing_file", None
        output_dir = Path(self._output_dir_fn()).resolve()
        candidate = (output_dir / filename).resolve()
        if candidate.parent != output_dir or not candidate.is_file():
            return "missing_file", None
        return "completed", candidate


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    return default


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _normalize_custom_loras(value: Any) -> str:
    if value is None or value == "":
        return "[]"
    if isinstance(value, str):
        parsed = json.loads(value)
        if not isinstance(parsed, list):
            raise ValueError("custom_loras must be a JSON array")
        return value
    if isinstance(value, list):
        return json.dumps(value)
    raise ValueError("custom_loras must be a list or JSON array string")


def _model_catalog(model_name_fn: Callable[[], str]) -> list[dict[str, Any]]:
    primary = model_name_fn()
    names = ["minimax-h3"]
    if primary not in names:
        names.append(primary)
    now = int(time.time())
    return [
        {
            "id": name,
            "object": "model",
            "created": now,
            "owned_by": "minimax-h3-studio",
        }
        for name in names
    ]


def _allowed_models(model_name_fn: Callable[[], str]) -> set[str]:
    return {
        "minimax-h3",
        model_name_fn(),
        "minimax-h3-nvfp4",
        "minimax-h3-bf16",
        "MiniMaxAI/MiniMax-H3",
        "lilcheaty/MiniMax-H3-NVFP4",
    }


def _mcp_tools(canvases: Mapping[str, tuple[int, int]], min_duration: float, max_duration: float) -> list[dict[str, Any]]:
    canvas_enum = list(canvases)
    return [
        {
            "name": "get_status",
            "description": "Check whether MiniMax-H3 is loaded and ready, plus queue depth and active job ID.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "list_options",
            "description": "Return valid canvas labels, duration/step limits, Turbo LoRA options, modes, and defaults.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "create_video_job",
            "description": (
                "Queue a MiniMax-H3 video + synchronized audio generation job. Returns immediately by default "
                "with a job ID and status; pass wait_seconds (>0, up to 300) to wait for completion. "
                "Poll with get_video_job and download the MP4 from content_url (with Bearer auth if H3_API_KEY is set)."
            ),
            "inputSchema": {
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "prompt": {"type": "string", "description": "Text prompt describing the video and soundtrack."},
                    "canvas": {
                        "type": "string",
                        "enum": canvas_enum,
                        "description": "Exact canvas preset label from list_options.",
                    },
                    "size": {
                        "type": "string",
                        "description": "Alternative OpenAI-style WxH size (e.g. '960x544' or '1280x720').",
                    },
                    "duration": {
                        "type": "number",
                        "minimum": min_duration,
                        "maximum": max_duration,
                        "description": f"Clip duration in seconds ({min_duration}–{max_duration}).",
                    },
                    "seconds": {
                        "type": "number",
                        "minimum": min_duration,
                        "maximum": max_duration,
                        "description": "Alias for duration.",
                    },
                    "steps": {"type": "integer", "minimum": 2, "maximum": 40, "default": 6},
                    "seed": {"type": "integer", "minimum": 0, "default": 42},
                    "lora": {
                        "type": "string",
                        "enum": ["", "larry", "larry_v4", "lightx", "dmad", "off"],
                        "description": "Turbo LoRA selector; empty string uses server default.",
                    },
                    "upsample": {
                        "type": "boolean",
                        "default": False,
                        "description": "Rewrite prompt via remote conditioner Space (not video upscaling).",
                    },
                    "mode": {"type": "string", "enum": ["basic", "reference"], "default": "basic"},
                    "image_url": {"type": "string", "description": "Optional first keyframe (http(s) URL or base64 data URI)."},
                    "last_image_url": {"type": "string", "description": "Optional last keyframe (http(s) URL or base64 data URI)."},
                    "reference_images": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Reference mode image URLs or base64 data URIs.",
                    },
                    "reference_videos": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Reference mode video URLs or base64 data URIs.",
                    },
                    "reference_audios": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Reference mode audio URLs or base64 data URIs.",
                    },
                    "custom_loras": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Optional stack of up to 4 custom LoRA specs.",
                    },
                    "wait_seconds": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": MAX_WAIT_SECONDS,
                        "default": 0,
                        "description": "Optional wait time (seconds) before returning the job status.",
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "get_video_job",
            "description": "Retrieve status, timings, refined prompt, error, and content_url for a video job.",
            "inputSchema": {
                "type": "object",
                "required": ["job_id"],
                "properties": {
                    "job_id": {"type": "string"},
                    "wait_seconds": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": MAX_WAIT_SECONDS,
                        "default": 0,
                        "description": "Optional long-poll timeout in seconds.",
                    },
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "list_video_jobs",
            "description": "List recent video jobs (newest first).",
            "inputSchema": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20}},
                "additionalProperties": False,
            },
        },
        {
            "name": "cancel_video_job",
            "description": "Cancel a queued video job before GPU execution begins.",
            "inputSchema": {
                "type": "object",
                "required": ["job_id"],
                "properties": {"job_id": {"type": "string"}},
                "additionalProperties": False,
            },
        },
        {
            "name": "inspect_lora",
            "description": "List safetensors files in a Hugging Face model repo without downloading weights.",
            "inputSchema": {
                "type": "object",
                "required": ["source"],
                "properties": {
                    "source": {"type": "string"},
                    "filename": {"type": "string", "default": ""},
                    "revision": {"type": "string", "default": ""},
                },
                "additionalProperties": False,
            },
        },
    ]


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_ok(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(data, indent=2)}],
        "structuredContent": data,
        "isError": False,
    }


def _tool_err(message: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": message}],
        "isError": True,
    }


def _build_job(
    params: Mapping[str, Any],
    *,
    canvases: Mapping[str, tuple[int, int]],
    default_canvas: str,
    min_duration: float,
    max_duration: float,
    model_name_fn: Callable[[], str],
    uploaded_files: dict[str, list[str]] | None = None,
) -> VideoJob:
    prompt = params.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("`prompt` must be a non-empty string")

    model = str(params.get("model") or "minimax-h3").strip()
    if model not in _allowed_models(model_name_fn):
        raise ValueError(f"Unsupported model '{model}'. Supported: {sorted(_allowed_models(model_name_fn))}")

    mode = str(params.get("mode") or "basic").strip().lower()
    if mode not in ("basic", "reference"):
        raise ValueError("`mode` must be 'basic' or 'reference'")

    canvas = _resolve_canvas(
        canvases,
        default_canvas,
        canvas=params.get("canvas"),
        size=params.get("size"),
    )
    height, width = canvases[canvas]

    raw_duration = params.get("duration")
    if raw_duration is None or raw_duration == "":
        raw_duration = params.get("seconds")
    if raw_duration is None or raw_duration == "":
        raw_duration = 5
    if isinstance(raw_duration, bool):
        raise ValueError("`duration`/`seconds` must be a number")
    try:
        duration = float(raw_duration)
    except (TypeError, ValueError) as error:
        raise ValueError("`duration`/`seconds` must be a number") from error
    if not math.isfinite(duration) or not (min_duration <= duration <= max_duration):
        raise ValueError(f"Duration must be between {min_duration} and {max_duration} seconds")

    raw_steps = params.get("steps")
    if isinstance(raw_steps, bool):
        raise ValueError("`steps` must be an integer")
    try:
        steps_f = 6.0 if raw_steps is None or raw_steps == "" else float(raw_steps)
    except (TypeError, ValueError) as error:
        raise ValueError("`steps` must be an integer") from error
    if not math.isfinite(steps_f) or not steps_f.is_integer():
        raise ValueError("`steps` must be an integer")
    steps = int(steps_f)
    if not (2 <= steps <= 40):
        raise ValueError("`steps` must be an integer between 2 and 40")

    raw_seed = params.get("seed")
    if isinstance(raw_seed, bool):
        raise ValueError("`seed` must be an integer")
    try:
        seed_f = 42.0 if raw_seed is None or raw_seed == "" else float(raw_seed)
    except (TypeError, ValueError) as error:
        raise ValueError("`seed` must be an integer") from error
    if not math.isfinite(seed_f) or not seed_f.is_integer():
        raise ValueError("`seed` must be an integer")
    seed = int(seed_f)
    if not (0 <= seed <= 2**53 - 1):
        raise ValueError("`seed` must be a non-negative safe integer")

    lora = str(params.get("lora") or "").strip()
    if lora and lora not in ("larry", "larry_v4", "lightx", "dmad", "off"):
        raise ValueError("`lora` must be one of: larry, larry_v4, lightx, dmad, off")

    upsample = _parse_bool(params.get("upsample"), False)
    use_lora = _parse_bool(params.get("use_lora"), True)
    custom_loras = _normalize_custom_loras(params.get("custom_loras"))

    uploaded_files = uploaded_files or {}
    temp_paths: list[str] = []
    for paths in uploaded_files.values():
        temp_paths.extend(paths)

    try:
        image_path = uploaded_files.get("image", [None])[0]
        if image_path is None:
            raw_img = params.get("image_url") if params.get("image_url") is not None else params.get("input_reference")
            image_path = _materialize_media_input(raw_img, default_ext=".png")
            if image_path:
                temp_paths.append(image_path)

        last_image_path = uploaded_files.get("last_image", [None])[0]
        if last_image_path is None:
            last_image_path = _materialize_media_input(params.get("last_image_url"), default_ext=".png")
            if last_image_path:
                temp_paths.append(last_image_path)

        ref_images = list(uploaded_files.get("reference_images", []))
        for item in _as_list(params.get("reference_images")):
            path = _materialize_media_input(item, default_ext=".png")
            if path:
                temp_paths.append(path)
                ref_images.append(path)

        ref_videos = list(uploaded_files.get("reference_videos", []))
        for item in _as_list(params.get("reference_videos")):
            path = _materialize_media_input(item, default_ext=".mp4")
            if path:
                temp_paths.append(path)
                ref_videos.append(path)

        ref_audios = list(uploaded_files.get("reference_audios", []))
        for item in _as_list(params.get("reference_audios")):
            path = _materialize_media_input(item, default_ext=".wav")
            if path:
                temp_paths.append(path)
                ref_audios.append(path)
    except Exception:
        _cleanup_paths(temp_paths)
        raise

    if mode == "reference" and (image_path or last_image_path):
        _cleanup_paths(temp_paths)
        raise ValueError("First/last keyframes belong to `basic` mode; pass reference_images in `reference` mode.")
    if mode == "basic" and (ref_images or ref_videos or ref_audios):
        _cleanup_paths(temp_paths)
        raise ValueError("Switch `mode` to 'reference' to supply reference media.")

    job_id = f"vid_{uuid.uuid4().hex}"
    kwargs: dict[str, Any] = {
        "prompt": prompt.strip(),
        "image_path": image_path,
        "last_image_path": last_image_path,
        "canvas": canvas,
        "duration": duration,
        "steps": steps,
        "seed": seed,
        "upsample": upsample,
        "use_lora": use_lora,
        "lora": lora,
        "mode": mode,
        "reference_images": ref_images or None,
        "reference_videos": ref_videos or None,
        "reference_audios": ref_audios or None,
        "custom_loras": custom_loras,
    }
    input_summary = {
        "has_first_keyframe": bool(image_path),
        "has_last_keyframe": bool(last_image_path),
        "reference_images": len(ref_images),
        "reference_videos": len(ref_videos),
        "reference_audios": len(ref_audios),
    }
    return VideoJob(
        id=job_id,
        model=model,
        prompt=prompt.strip(),
        canvas=canvas,
        size=f"{width}x{height}",
        duration=duration,
        steps=steps,
        seed=seed,
        lora=lora,
        upsample=upsample,
        mode=mode,
        custom_loras=custom_loras,
        created_at=int(time.time()),
        input_summary=input_summary,
        _kwargs=kwargs,
        _temp_paths=temp_paths,
    )


async def _save_upload_file(upload: Any, *, default_ext: str = ".bin", max_bytes: int = MAX_MEDIA_BYTES) -> str:
    suffix = _suffix_from_hint(getattr(upload, "content_type", None), getattr(upload, "filename", "") or "", default_ext)
    fd, temp_path = tempfile.mkstemp(prefix="h3-agent-upload-", suffix=suffix)
    total = 0
    try:
        with os.fdopen(fd, "wb") as handle:
            while True:
                chunk = await upload.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Uploaded file exceeds {max_bytes // (1024 * 1024)} MiB limit")
                handle.write(chunk)
        if total == 0:
            raise ValueError("Uploaded file is empty")
        return temp_path
    except Exception:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise


def _openai_error(status_code: int, message: str, error_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": error_type}},
    )


def register_agent_api(
    app: Any,
    *,
    generate_fn: Callable[..., Any],
    status_fn: Callable[[], dict[str, Any]],
    config_fn: Callable[[], dict[str, Any]],
    inspect_lora_fn: Callable[..., dict[str, Any]],
    canvases: Mapping[str, tuple[int, int]],
    default_canvas: str,
    min_duration: float,
    max_duration: float,
    output_dir_fn: Callable[[], str],
    model_name_fn: Callable[[], str] = lambda: "minimax-h3",
    share_url_fn: Callable[[], str | None] | None = None,
    log_buffer: LogBuffer | None = None,
) -> VideoJobStore:
    """Register `/mcp` (Streamable HTTP MCP), `/v1/*` (OpenAI-compatible Video API), and `/logs` on `app`."""
    active_logs = log_buffer if log_buffer is not None else LOG_BUFFER
    tee_active = _env_flag("H3_LOG_CAPTURE", True) and log_buffer is None
    if tee_active:
        active_logs.install_stream_tee()
    store = VideoJobStore(generate_fn=generate_fn, output_dir_fn=output_dir_fn, log_buffer=active_logs)
    tools = _mcp_tools(canvases, min_duration, max_duration)

    def _base_url(request: Request) -> str:
        return _public_base_url(request, share_url_fn=share_url_fn)

    if not os.environ.get("H3_API_KEY", "").strip():
        msg = "H3_API_KEY is unset; /mcp and /v1/* are open without auth. Set H3_API_KEY on public hosts."
        if not tee_active:
            active_logs.add(msg, level="warn", source="auth")
        print(f"[auth] {msg}", flush=True)
    else:
        auth_msg = "Bearer auth enabled for /mcp and /v1/* via H3_API_KEY"
        if not tee_active:
            active_logs.add(auth_msg, level="info", source="auth")
        print(f"[auth] {auth_msg}", flush=True)

    reg_msg = "Agent API registered: POST /mcp · GET /v1/models · POST /v1/videos · GET /logs"
    if not tee_active:
        active_logs.add(reg_msg, level="info", source="agent")
    print(f"[agent] {reg_msg}", flush=True)

    # ------------------------------------------------------------------
    # Live server logs endpoint (`GET /logs`) for the Studio UI
    # ------------------------------------------------------------------
    @app.get("/logs")
    def get_logs(request: Request, since: int = 0, limit: int = 200):
        if not _env_flag("H3_PUBLIC_LOGS", True):
            err = _auth_error(request)
            if err is not None:
                return err
        lines, next_since, buffered = active_logs.since(since_seq=max(0, int(since)), limit=limit)
        status_payload = status_fn()
        return {
            "ready": bool(status_payload.get("ready")),
            "status": status_payload.get("status", ""),
            "queue": store.summary(),
            "lines": lines,
            "next_since": next_since,
            "buffered": buffered,
        }

    # ------------------------------------------------------------------
    # OpenAI-compatible Video API (`/v1/models`, `/v1/videos*`)
    # ------------------------------------------------------------------
    @app.get("/v1/models")
    def list_models(request: Request):
        err = _auth_error(request)
        if err is not None:
            return err
        return {"object": "list", "data": _model_catalog(model_name_fn)}

    @app.post("/v1/videos")
    async def create_video(request: Request):
        err = _auth_error(request)
        if err is not None:
            return err
        content_type = request.headers.get("content-type", "").lower()
        uploaded_files: dict[str, list[str]] = {}
        try:
            if "multipart/form-data" in content_type:
                form = await request.form()
                params: dict[str, Any] = {}
                for key, value in form.multi_items():
                    if hasattr(value, "read") and hasattr(value, "filename"):
                        if not value.filename:
                            continue
                        mapped_key = "image" if key in ("input_reference", "image", "image_path") else (
                            "last_image" if key in ("last_image", "last_image_path") else key
                        )
                        if mapped_key not in ("image", "last_image", "reference_images", "reference_videos", "reference_audios"):
                            continue
                        ext = ".mp4" if mapped_key == "reference_videos" else (".wav" if mapped_key == "reference_audios" else ".png")
                        saved = await _save_upload_file(value, default_ext=ext)
                        uploaded_files.setdefault(mapped_key, []).append(saved)
                    elif key in ("reference_images", "reference_videos", "reference_audios"):
                        params.setdefault(key, []).append(value)
                    else:
                        params[key] = value
            else:
                try:
                    params = await request.json()
                except Exception:
                    return _openai_error(400, "Invalid JSON body")
                if not isinstance(params, Mapping):
                    raise ValueError("Request body must be a JSON object")

            job = await run_in_threadpool(
                lambda: _build_job(
                    params,
                    canvases=canvases,
                    default_canvas=default_canvas,
                    min_duration=min_duration,
                    max_duration=max_duration,
                    model_name_fn=model_name_fn,
                    uploaded_files=uploaded_files,
                )
            )
        except ValueError as error:
            _cleanup_paths([p for paths in uploaded_files.values() for p in paths])
            return _openai_error(400, str(error))

        try:
            payload = store.enqueue(job)
        except OverflowError as error:
            return _openai_error(429, str(error), "rate_limit_error")

        base_url = _base_url(request)
        return store.get(job.id, base_url=base_url) or payload

    @app.get("/v1/videos")
    def list_videos(request: Request, limit: int = 20, order: str = "desc"):
        err = _auth_error(request)
        if err is not None:
            return err
        base_url = _base_url(request)
        data, has_more = store.list_page(limit=limit, order=order, base_url=base_url)
        return {
            "object": "list",
            "data": data,
            "first_id": data[0]["id"] if data else None,
            "last_id": data[-1]["id"] if data else None,
            "has_more": has_more,
        }

    @app.get("/v1/videos/{video_id}")
    def get_video(video_id: str, request: Request):
        err = _auth_error(request)
        if err is not None:
            return err
        payload = store.get(video_id, base_url=_base_url(request))
        if payload is None:
            return _openai_error(404, f"Video job '{video_id}' not found", "not_found_error")
        return payload

    @app.get("/v1/videos/{video_id}/content")
    def get_video_content(video_id: str, request: Request):
        err = _auth_error(request)
        if err is not None:
            return err
        state, path = store.resolve_video_file(video_id)
        if state == "not_found":
            return _openai_error(404, f"Video job '{video_id}' not found", "not_found_error")
        if state in ("queued", "in_progress"):
            return _openai_error(409, f"Video job '{video_id}' is still {state}", "conflict_error")
        if state != "completed" or path is None:
            return _openai_error(404, f"Video file for '{video_id}' is unavailable (status={state})", "not_found_error")
        return FileResponse(str(path), media_type="video/mp4", filename=f"{video_id}.mp4")

    @app.delete("/v1/videos/{video_id}")
    def delete_video(video_id: str, request: Request):
        err = _auth_error(request)
        if err is not None:
            return err
        outcome, payload = store.delete(video_id)
        if outcome == "not_found":
            return _openai_error(404, f"Video job '{video_id}' not found", "not_found_error")
        if outcome == "running":
            return _openai_error(409, f"Video job '{video_id}' is currently running and cannot be deleted", "conflict_error")
        return payload

    # ------------------------------------------------------------------
    # MCP Streamable HTTP endpoint (`/mcp`)
    # ------------------------------------------------------------------
    def _call_mcp_tool(name: str, args: Mapping[str, Any], base_url: str) -> dict[str, Any]:
        if name == "get_status":
            return _tool_ok({**status_fn(), "queue": store.summary()})
        if name == "list_options":
            return _tool_ok({**config_fn(), "models": [m["id"] for m in _model_catalog(model_name_fn)]})
        if name == "create_video_job":
            job = _build_job(
                args,
                canvases=canvases,
                default_canvas=default_canvas,
                min_duration=min_duration,
                max_duration=max_duration,
                model_name_fn=model_name_fn,
            )
            store.enqueue(job)
            wait_seconds = float(args.get("wait_seconds") or 0)
            if wait_seconds > 0:
                payload = store.wait_for(job.id, wait_seconds, base_url=base_url)
            else:
                payload = store.get(job.id, base_url=base_url)
            return _tool_ok(payload or job.to_dict(base_url=base_url))
        if name == "get_video_job":
            job_id = str(args.get("job_id") or "").strip()
            if not job_id:
                return _tool_err("`job_id` is required")
            wait_seconds = float(args.get("wait_seconds") or 0)
            payload = (
                store.wait_for(job_id, wait_seconds, base_url=base_url)
                if wait_seconds > 0
                else store.get(job_id, base_url=base_url)
            )
            if payload is None:
                return _tool_err(f"Video job '{job_id}' not found")
            return _tool_ok(payload)
        if name == "list_video_jobs":
            limit = int(args.get("limit") or 20)
            return _tool_ok({"jobs": store.list(limit=limit, base_url=base_url), "queue": store.summary()})
        if name == "cancel_video_job":
            job_id = str(args.get("job_id") or "").strip()
            if not job_id:
                return _tool_err("`job_id` is required")
            outcome, payload = store.cancel(job_id, base_url=base_url)
            if outcome == "not_found":
                return _tool_err(f"Video job '{job_id}' not found")
            return _tool_ok({"outcome": outcome, "job": payload})
        if name == "inspect_lora":
            source = str(args.get("source") or "").strip()
            if not source:
                return _tool_err("`source` is required")
            result = inspect_lora_fn(source, str(args.get("filename") or ""), str(args.get("revision") or ""))
            return _tool_ok(dict(result))
        return _tool_err(f"Unknown tool '{name}'")

    def _handle_rpc(msg: Any, base_url: str) -> tuple[dict[str, Any] | None, str | None]:
        if not isinstance(msg, Mapping) or msg.get("jsonrpc") != "2.0" or "method" not in msg:
            req_id = msg.get("id") if isinstance(msg, Mapping) else None
            return _jsonrpc_error(req_id, -32600, "Invalid JSON-RPC request"), None

        method = msg["method"]
        req_id = msg.get("id")
        is_notification = "id" not in msg
        params = msg.get("params") if isinstance(msg.get("params"), Mapping) else {}

        if is_notification or method.startswith("notifications/"):
            return None, None

        if method == "initialize":
            requested = str(params.get("protocolVersion") or "")
            protocol = requested if requested in MCP_PROTOCOL_VERSIONS else MCP_PROTOCOL_VERSIONS[0]
            session_id = uuid.uuid4().hex
            return (
                _jsonrpc_result(
                    req_id,
                    {
                        "protocolVersion": protocol,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": "minimax-h3-studio", "version": "1.0.0"},
                        "instructions": (
                            "MiniMax-H3 video + synchronized audio generator. Call list_options to inspect valid "
                            "canvases and Turbo LoRAs, create_video_job to queue a clip, get_video_job to poll "
                            "until status='completed', then download content_url (using Authorization: Bearer "
                            "<H3_API_KEY> when authentication is configured)."
                        ),
                    },
                ),
                session_id,
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {}), None

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": tools}), None

        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or not tool_name:
                return _jsonrpc_error(req_id, -32602, "Tool `name` is required"), None
            raw_args = params.get("arguments")
            if raw_args is None:
                raw_args = {}
            if not isinstance(raw_args, Mapping):
                return _jsonrpc_error(req_id, -32602, "Tool `arguments` must be an object"), None
            if tool_name not in {t["name"] for t in tools}:
                return _jsonrpc_error(req_id, -32602, f"Unknown tool '{tool_name}'"), None
            try:
                return _jsonrpc_result(req_id, _call_mcp_tool(tool_name, raw_args, base_url)), None
            except (ValueError, OverflowError) as error:
                return _jsonrpc_result(req_id, _tool_err(str(error))), None
            except Exception as error:
                return _jsonrpc_result(req_id, _tool_err(f"{type(error).__name__}: {error}")), None

        return _jsonrpc_error(req_id, -32601, f"Method '{method}' not found"), None

    @app.post("/mcp")
    async def mcp_endpoint(request: Request):
        err = _auth_error(request)
        if err is not None:
            return err
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content=_jsonrpc_error(None, -32700, "Parse error"))

        base_url = _base_url(request)
        if isinstance(body, list):
            if not body:
                return JSONResponse(status_code=400, content=_jsonrpc_error(None, -32600, "Empty batch"))
            responses = []
            session_id = None
            for item in body:
                resp, sid = await run_in_threadpool(_handle_rpc, item, base_url)
                if sid:
                    session_id = sid
                if resp is not None:
                    responses.append(resp)
            if not responses:
                return Response(status_code=202)
            headers = {"Mcp-Session-Id": session_id} if session_id else {}
            return JSONResponse(content=responses, headers=headers)

        resp, session_id = await run_in_threadpool(_handle_rpc, body, base_url)
        if resp is None:
            return Response(status_code=202)
        headers = {"Mcp-Session-Id": session_id} if session_id else {}
        return JSONResponse(content=resp, headers=headers)

    @app.get("/mcp")
    def mcp_get(request: Request):
        err = _auth_error(request)
        if err is not None:
            return err
        return Response(status_code=405, headers={"Allow": "POST, DELETE"})

    @app.delete("/mcp")
    def mcp_delete(request: Request):
        err = _auth_error(request)
        if err is not None:
            return err
        return Response(status_code=204)

    return store
