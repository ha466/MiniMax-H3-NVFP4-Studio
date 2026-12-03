"""Ordered multimodal references for the experimental shared-weight Ref2VA workflow.

The reference pipeline deliberately reuses the running FL2VA transformer. It does not load the official
``transformer_ref`` checkpoint, so this is not equivalent to the released Ref2VA model. Media inspection is CPU
work; decoding into MiniMaxH3 reference objects belongs inside the GPU worker to avoid pickling decoded clips.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from collections.abc import Mapping

FPS, FRAMES_PER_CHUNK, LATENTS_PER_CHUNK = 24, 17, 5
MAX_COUNTS = {"image": 9, "audio": 3, "video": 3}
MAX_REFERENCES = 12
MIN_MEDIA_SECONDS, MAX_MEDIA_SECONDS = 2.0, 15.0
MAX_FILE_BYTES = 128 * 1024 * 1024
MAX_TOTAL_BYTES = 384 * 1024 * 1024
MAX_DECODED_BYTES = int(os.environ.get("H3_MAX_DECODED_REFERENCE_BYTES", str(2 * 1024**3)))
MAX_IMAGE_PIXELS, MAX_VIDEO_PIXELS = 40_000_000, 16_777_216
EXTENSIONS = {
    "image": {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"},
    "video": {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"},
    "audio": {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".aiff", ".aif"},
}
EXPERIMENTAL_NOTICE = (
    "Experimental multimodal references reuse the current FL2VA weights; the official Ref2VA checkpoint is not loaded."
)


def _file_path(value) -> str:
    if isinstance(value, Mapping):
        value = value.get("path")
    elif not isinstance(value, (str, os.PathLike)):
        value = getattr(value, "path", None)
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        raise ValueError("Each reference needs an uploaded local file path.")
    if str(value).lower().startswith(("http:", "https:", "file:")):
        raise ValueError("References must be uploaded files, not URLs.")
    path = Path(value).resolve()
    if not path.is_file():
        raise ValueError(f"Reference file does not exist: {path.name}.")
    return str(path)


def _duration(stream, container, av_module):
    value = None
    if stream.duration is not None and stream.time_base is not None:
        value = float(stream.duration * stream.time_base)
    elif container.duration is not None:
        value = float(container.duration / av_module.time_base)
    if value is None or not math.isfinite(value) or value <= 0:
        raise ValueError("Cannot determine a positive reference duration; export the clip as MP4 or WAV and retry.")
    return value


def probe(path: str, kind: str) -> dict:
    """Inspect an image or media container without expanding the full clip into memory."""
    if kind == "image":
        from PIL import Image

        try:
            with Image.open(path) as image:
                width, height = image.size
                if width * height > MAX_IMAGE_PIXELS:
                    raise ValueError(f"Reference images may contain at most {MAX_IMAGE_PIXELS:,} pixels.")
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("Use a still image or upload animation as a video reference.")
                if image.getexif().get(274) in (5, 6, 7, 8):
                    width, height = height, width
                if not 0.25 <= width / height <= 4:
                    raise ValueError("Reference image aspect ratios must be between 1:4 and 4:1.")
            # getexif() may finish decoding a PNG. verify() requires a fresh file handle.
            with Image.open(path) as image:
                image.verify()
        except ValueError:
            raise
        except Exception as error:
            raise ValueError(f"Cannot read reference image {Path(path).name}: {error}") from error
        return {"width": width, "height": height, "has_audio": False,
                "video_seconds": None, "audio_seconds": None, "fps": None}

    import av

    try:
        with av.open(path) as container:
            video = container.streams.video[0] if kind == "video" and container.streams.video else None
            audio = container.streams.audio[0] if container.streams.audio else None
            if kind == "video" and video is None:
                raise ValueError("The video reference contains no video stream.")
            if kind == "audio" and audio is None:
                raise ValueError("The audio reference contains no audio stream.")
            width, height, fps, video_seconds = None, None, None, None
            if video is not None:
                width, height = int(video.width), int(video.height)
                if width <= 0 or height <= 0 or width * height > MAX_VIDEO_PIXELS:
                    raise ValueError(f"Reference video frames may contain at most {MAX_VIDEO_PIXELS:,} pixels.")
                if not 0.25 <= width / height <= 4:
                    raise ValueError("Reference video aspect ratios must be between 1:4 and 4:1.")
                fps = float(video.average_rate or video.guessed_rate or 0)
                if not math.isfinite(fps) or fps <= 0 or fps > 120:
                    raise ValueError("Reference video frame rates must be positive and at most 120 fps.")
                video_seconds = _duration(video, container, av)
            audio_seconds = _duration(audio, container, av) if audio is not None else None
            if audio is not None:
                if audio_seconds > MAX_MEDIA_SECONDS + 0.001:
                    raise ValueError("Reference soundtracks, including video audio, must not exceed 15 seconds.")
                channels = audio.codec_context.channels
                if channels not in (1, 2):
                    raise ValueError("Reference soundtracks must be mono or stereo; export a stereo mix first.")
            return {"width": width, "height": height, "fps": fps, "video_seconds": video_seconds,
                    "audio_seconds": audio_seconds, "has_audio": audio is not None}
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Cannot read reference {Path(path).name}: {error}") from error


def normalize_references(references) -> list[dict]:
    """Validate ordered ``{kind, path}`` records and return metadata safe to send to the worker.

    Paths may be strings or Gradio FileData objects/dicts. Extra input metadata is ignored and recomputed locally.
    Counts and upload limits are checked before media is opened; labels include audio carried by video files.
    """
    if not isinstance(references, (list, tuple)) or not references:
        raise ValueError("Add at least one image or video reference.")
    if len(references) > MAX_REFERENCES:
        raise ValueError(f"At most {MAX_REFERENCES} reference files are supported.")
    normalized, counts, total_bytes = [], dict.fromkeys(MAX_COUNTS, 0), 0
    for entry in references:
        if not isinstance(entry, Mapping) or entry.get("kind") not in MAX_COUNTS:
            raise ValueError("Each reference must have kind image, audio or video.")
        kind = entry["kind"]
        counts[kind] += 1
        if counts[kind] > MAX_COUNTS[kind]:
            raise ValueError(f"At most {MAX_COUNTS[kind]} {kind} references are supported.")
        path = _file_path(entry.get("path"))
        if Path(path).suffix.lower() not in EXTENSIONS[kind]:
            raise ValueError(f"Unsupported {kind} file format: {Path(path).suffix or '(no extension)'}.")
        size = os.path.getsize(path)
        if not 0 < size <= MAX_FILE_BYTES:
            raise ValueError(f"Each reference must be nonempty and at most {MAX_FILE_BYTES // (1024 * 1024)} MiB.")
        total_bytes += size
        if total_bytes > MAX_TOTAL_BYTES:
            raise ValueError(f"Reference uploads may total at most {MAX_TOTAL_BYTES // (1024 * 1024)} MiB.")
        normalized.append({"kind": kind, "path": path, "name": Path(path).name, "size": size})
    if not (counts["image"] or counts["video"]):
        raise ValueError("Audio references need at least one image or video reference alongside them.")

    seconds_by_kind = {"audio": 0.0, "video": 0.0}
    labels = {"image": 0, "audio": 0, "video": 0}
    for entry in normalized:
        entry.update(probe(entry["path"], entry["kind"]))
        kind = entry["kind"]
        if kind != "image":
            seconds = entry[f"{kind}_seconds"]
            if seconds is None or not MIN_MEDIA_SECONDS - 0.001 <= seconds <= MAX_MEDIA_SECONDS + 0.001:
                raise ValueError(f"Each {kind} reference must last 2–15 seconds.")
            seconds_by_kind[kind] += seconds
            if seconds_by_kind[kind] > MAX_MEDIA_SECONDS + 0.001:
                raise ValueError(f"The total duration of {kind} references must not exceed 15 seconds.")
        entry["labels"] = []
        if entry["has_audio"]:
            labels["audio"] += 1
            entry["labels"].append(f"<Audio {labels['audio']}>")
        if kind in ("image", "video"):
            labels[kind] += 1
            label = "Picture" if kind == "image" else "Video"
            entry["labels"].append(f"<{label} {labels[kind]}>")
    if decoded_reference_bytes(normalized) > MAX_DECODED_BYTES:
        raise ValueError(
            f"Estimated decoded reference memory exceeds {MAX_DECODED_BYTES / 1024**3:g} GiB. "
            "Trim the clips, lower their resolution or frame rate, or use fewer references. "
            "Compressed file size does not reflect decoded memory use."
        )
    return normalized


def grouped_references(image_paths=None, audio_paths=None, video_paths=None) -> list[dict]:
    """UI reading order: images, then independent audio, then videos with their soundtracks."""
    references = []
    for kind, values in (("image", image_paths), ("audio", audio_paths), ("video", video_paths)):
        if values is None:
            continue
        if not isinstance(values, (list, tuple)):
            values = [values]
        references.extend({"kind": kind, "path": value} for value in values if value is not None)
    return normalize_references(references)


def resolve_num_frames(references: list[dict], requested_num_frames: int, min_duration: float = 2.0) -> int:
    """Resolve the worker's frame count, optionally from the only audio-bearing reference."""
    if isinstance(requested_num_frames, bool):
        raise ValueError("The requested frame count must be a nonnegative integer.")
    try:
        number = float(requested_num_frames)
        if not math.isfinite(number) or number < 0 or not number.is_integer():
            raise ValueError
        frames = int(number)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("The requested frame count must be a nonnegative integer.") from error
    if frames == 0:
        soundtracks = [entry for entry in references if entry["has_audio"]]
        if len(soundtracks) != 1:
            raise ValueError("Matching duration requires exactly one reference soundtrack, including video audio.")
        duration = soundtracks[0]["audio_seconds"]
        if duration is None or not min_duration <= duration <= 15.0:
            raise ValueError("The reference soundtrack is outside the supported output duration.")
        frames = round(duration * FPS)
    frames += (LATENTS_PER_CHUNK - frames) % FRAMES_PER_CHUNK
    if not min_duration <= frames / FPS <= 15.0:
        raise ValueError("The aligned output duration is outside the supported range; choose 2–14 seconds.")
    return frames


def _canvas_size(width: int, height: int) -> tuple[int, int]:
    ratio = width / height
    target_width, target_height = (768 * ratio, 768) if ratio >= 1 else (768, 768 / ratio)
    if target_width * target_height > 768 * 1344:
        scale = (768 * 1344 / (target_width * target_height)) ** 0.5
        target_width, target_height = target_width * scale, target_height * scale
    return max(32, round(target_height / 32) * 32), max(32, round(target_width / 32) * 32)


def decoded_reference_bytes(references: list[dict]) -> int:
    """Estimate peak RGB host storage during file decode and reference normalization.

    ``from_file`` holds individual raw frames and a contiguous stack simultaneously; all decoded originals remain
    alive while setup constructs normalized references. Normalization likewise temporarily holds its frame list and
    contiguous stack. Account for those copies instead of equating a compressed upload with its decoded size.
    The normalization estimate uses the full reference duration (up to the validated 15 s), so it also protects the
    remote conditioner before the requested output frame count is known. Audio allocations are small relative to
    video, and the existing upload and 15-second limits bound them separately.
    """
    raw_sizes, normalized_sizes = [], []
    for entry in references:
        if entry["kind"] == "image":
            raw_sizes.append(entry["width"] * entry["height"] * 3)
            scale = 2048 / min(entry["width"], entry["height"])
            height, width = (max(32, round(entry[axis] * scale / 32) * 32) for axis in ("height", "width"))
            normalized_sizes.append(height * width * 3)
        elif entry["kind"] == "video":
            frames = max(1, math.ceil(entry["fps"] * entry["video_seconds"]))
            raw_sizes.append(entry["width"] * entry["height"] * frames * 3)
            height, width = _canvas_size(entry["width"], entry["height"])
            frames = max(1, math.ceil(FPS * entry["video_seconds"]))
            normalized_sizes.append(height * width * frames * 3)
    originals = sum(raw_sizes)
    decode_peak = originals + max(raw_sizes, default=0)
    normalization_peak = originals + sum(normalized_sizes) + max(normalized_sizes, default=0)
    return max(decode_peak, normalization_peak)


def reference_rows(references: list[dict], num_frames: int) -> int:
    """Estimate packed reference rows from validated metadata, without decoding or loading diffusers."""
    rows = 0
    for entry in references:
        if entry["kind"] == "image":
            scale = 2048 / min(entry["width"], entry["height"])
            height, width = (max(32, round(entry[axis] * scale / 32) * 32) for axis in ("height", "width"))
            rows += (height // 32) * (width // 32)
        elif entry["kind"] == "video":
            height, width = _canvas_size(entry["width"], entry["height"])
            frames = min(round(entry["video_seconds"] * FPS), num_frames)
            chunks = max(1, (frames - LATENTS_PER_CHUNK) // FRAMES_PER_CHUNK)
            rows += (5 * chunks + 2) * (height // 32) * (width // 32)
        if entry["has_audio"]:
            rows += round(min(entry["audio_seconds"], num_frames / FPS) * 40) * 2
    return rows


def build_references(references: list[dict]):
    """Decode validated files inside the GPU worker; rates and video soundtracks are retained."""
    from diffusers.modular_pipelines.minimax_h3 import (
        MiniMaxH3AudioReference,
        MiniMaxH3ImageReference,
        MiniMaxH3VideoReference,
    )

    classes = {"image": MiniMaxH3ImageReference, "audio": MiniMaxH3AudioReference,
               "video": MiniMaxH3VideoReference}
    return [classes[entry["kind"]].from_file(entry["path"]) for entry in references]


from h3_runtime import is_nvfp4_transformer as _is_nvfp4_transformer


def build_shared_reference_pipeline(
    base_pipe,
    model_repo: str,
    *,
    config_dir: str | None = None,
    allow_lazy: bool | None = None,
):
    """Build only the reference workflow; share existing components without triggering model weight downloads.

    In BF16 mode (default 2-arg path), ``transformer_ref`` aliases ``base_pipe.transformer`` and all loaded
    components are verified by identity. In NVFP4/lazy mode (``config_dir`` provided, ``allow_lazy=True``,
    ``H3NVFP4Transformer``, or ``_h3_nvfp4_lazy``), local config snapshots supply ``modular_model_index.json``
    and ``transformer_ref``/VAEs may remain ``None`` until ``StageSwapManager`` loads them on demand.
    """
    from h3_split_blocks import MiniMaxH3Ref2VAGeneratorBlocks

    is_nvfp4 = _is_nvfp4_transformer(getattr(base_pipe, "transformer", None))
    is_lazy = (
        bool(allow_lazy)
        if allow_lazy is not None
        else bool(config_dir is not None or is_nvfp4 or getattr(base_pipe, "_h3_nvfp4_lazy", False))
    )

    core_names = ("scheduler", "audio_scheduler", "image_processor", "video_processor")
    vae_names = ("vae", "audio_vae")
    if is_lazy:
        missing = [name for name in core_names if getattr(base_pipe, name, None) is None]
        if missing:
            raise ValueError(f"Cannot build the lazy reference workflow: missing core components {missing}.")
        shared = {name: getattr(base_pipe, name) for name in core_names}
        for name in vae_names:
            if (comp := getattr(base_pipe, name, None)) is not None:
                shared[name] = comp
        if (t_ref := getattr(base_pipe, "transformer_ref", None)) is not None:
            shared["transformer_ref"] = t_ref
        init_target = config_dir
        if init_target is None:
            if os.path.isdir(str(model_repo)):
                init_target = str(model_repo)
            else:
                from h3_runtime import ensure_config_snapshot

                init_target = ensure_config_snapshot(model_repo, include_text_encoder=False)
    else:
        names = (*vae_names, *core_names)
        missing = [name for name in ("transformer", *names) if getattr(base_pipe, name, None) is None]
        if missing:
            raise ValueError(f"Cannot build the shared reference workflow: missing loaded components {missing}.")
        shared = {name: getattr(base_pipe, name) for name in names}
        shared["transformer_ref"] = base_pipe.transformer
        init_target = config_dir if config_dir is not None else model_repo

    reference_pipe = MiniMaxH3Ref2VAGeneratorBlocks().init_pipeline(init_target)
    reference_pipe.update_components(**shared)
    for name, component in shared.items():
        if getattr(reference_pipe, name, None) is not component:
            raise RuntimeError(f"The reference pipeline did not retain shared component {name}.")
    if is_lazy:
        reference_pipe._h3_nvfp4_lazy = True
    return reference_pipe
