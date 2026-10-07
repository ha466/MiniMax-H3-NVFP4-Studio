from pathlib import Path
from types import SimpleNamespace
import sys
import wave

import pytest

import h3_reference as refs


@pytest.fixture
def image_file(tmp_path):
    from PIL import Image

    path = tmp_path / "subject.png"
    Image.new("RGB", (64, 64), "blue").save(path)
    return str(path)


def audio_file(tmp_path, seconds=2, name="voice.wav", channels=1):
    path = tmp_path / name
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(b"\0\0" * (int(seconds * 8000) * channels))
    return str(path)


def video_file(tmp_path, seconds=2, name="motion.mp4"):
    import av
    import numpy as np

    path = tmp_path / name
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for index in range(int(seconds * 24)):
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), index, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return str(path)


def test_grouped_uploads_keep_fixed_order_and_read_actual_media(tmp_path, image_file):
    audio = audio_file(tmp_path)
    video = video_file(tmp_path)
    result = refs.grouped_references([{"path": image_file}], [SimpleNamespace(path=audio)], [video])
    assert [entry["kind"] for entry in result] == ["image", "audio", "video"]
    assert [entry["labels"] for entry in result] == [["<Picture 1>"], ["<Audio 1>"], ["<Video 1>"]]
    assert result[1]["audio_seconds"] == pytest.approx(2)
    assert result[2]["video_seconds"] == pytest.approx(2)
    assert result[2]["fps"] == pytest.approx(24)
    assert all(Path(entry["path"]).is_absolute() for entry in result)
    assert refs.resolve_num_frames(result, 0) == 56


def test_order_and_audio_labels_include_video_soundtracks(monkeypatch, tmp_path, image_file):
    video, audio = tmp_path / "clip.mp4", tmp_path / "voice.wav"
    video.write_bytes(b"clip")
    audio.write_bytes(b"audio")
    original_probe = refs.probe

    def metadata(path, kind):
        if kind == "image":
            return original_probe(path, kind)
        return {"width": 64, "height": 64, "fps": 24, "has_audio": True,
                "video_seconds": 2 if kind == "video" else None, "audio_seconds": 2}

    monkeypatch.setattr(refs, "probe", metadata)
    result = refs.normalize_references([
        {"kind": "video", "path": video}, {"kind": "audio", "path": audio},
        {"kind": "image", "path": image_file},
    ])
    assert [entry["labels"] for entry in result] == [["<Audio 1>", "<Video 1>"], ["<Audio 2>"], ["<Picture 1>"]]
    with pytest.raises(ValueError, match="exactly one"):
        refs.resolve_num_frames(result, 0)


@pytest.mark.parametrize("entries,match", [([], "at least one"), ([{"kind": "other", "path": "x"}], "kind"),
                                           ([{"kind": "image", "path": "https://example.com/x.png"}], "uploaded")])
def test_invalid_records_fail_before_any_decode(entries, match):
    with pytest.raises(ValueError, match=match):
        refs.normalize_references(entries)


def test_counts_empty_files_and_spoofed_metadata_rejected(tmp_path, image_file):
    with pytest.raises(ValueError, match="At most 9"):
        refs.grouped_references([image_file] * 10)
    with pytest.raises(ValueError, match="At most 12"):
        refs.normalize_references([{"kind": "image", "path": image_file}] * 13)
    empty = tmp_path / "empty.png"
    empty.touch()
    with pytest.raises(ValueError, match="nonempty"):
        refs.grouped_references([empty])
    result = refs.normalize_references([{"kind": "image", "path": image_file, "width": 9000,
                                         "has_audio": True, "labels": ["bad"]}])
    assert result[0]["width"] == 64
    assert result[0]["has_audio"] is False


def test_file_and_total_size_limits(monkeypatch, image_file):
    size = Path(image_file).stat().st_size
    monkeypatch.setattr(refs, "MAX_FILE_BYTES", size - 1)
    with pytest.raises(ValueError, match="Each reference"):
        refs.grouped_references([image_file])
    monkeypatch.setattr(refs, "MAX_FILE_BYTES", size * 2)
    monkeypatch.setattr(refs, "MAX_TOTAL_BYTES", size)
    with pytest.raises(ValueError, match="total"):
        refs.grouped_references([image_file, image_file])


def test_audio_only_and_duration_limits(tmp_path, image_file):
    audio = audio_file(tmp_path)
    with pytest.raises(ValueError, match="alongside"):
        refs.grouped_references(audio_paths=[audio])
    short = audio_file(tmp_path, 1, "short.wav")
    with pytest.raises(ValueError, match="2–15"):
        refs.grouped_references([image_file], [short])
    eight = audio_file(tmp_path, 8, "eight.wav")
    with pytest.raises(ValueError, match="total duration"):
        refs.grouped_references([image_file], [eight, eight])
    surround = audio_file(tmp_path, channels=3, name="surround.wav")
    with pytest.raises(ValueError, match="mono or stereo"):
        refs.grouped_references([image_file], [surround])


def test_image_validation_limits_and_corrupt_files(tmp_path):
    from PIL import Image

    wide = tmp_path / "wide.png"
    Image.new("RGB", (640, 32)).save(wide)
    with pytest.raises(ValueError, match="aspect ratios"):
        refs.grouped_references([wide])
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Cannot read"):
        refs.grouped_references([corrupt])


@pytest.mark.parametrize("frames,expected", [(48, 56), (120, 124), (336, 345), (345, 345)])
def test_frame_alignment(frames, expected):
    assert refs.resolve_num_frames([], frames) == expected


@pytest.mark.parametrize("frames", [-1, 1, 360, float("nan"), float("inf"), 120.5, True])
def test_bad_frame_counts(frames):
    with pytest.raises(ValueError):
        refs.resolve_num_frames([], frames)


def test_matching_long_soundtrack_rejects_alignment_past_ceiling():
    with pytest.raises(ValueError, match="aligned"):
        refs.resolve_num_frames([{"has_audio": True, "audio_seconds": 14.99}], 0)


def test_reference_row_budget_uses_own_geometry_and_truncated_audio():
    entries = [{"kind": "image", "width": 1344, "height": 768, "has_audio": False},
               {"kind": "video", "width": 1344, "height": 768, "video_seconds": 2.5,
                "audio_seconds": 15, "has_audio": True}]
    # Image -> 3584x2048 = 7168 rows. 60 video frames snap down to56 ->17 latent frames.
    assert refs.reference_rows(entries, 124) == 7168 + 17 * 42 * 24 + round(124 / 24 * 40) * 2
    assert refs.reference_rows([], 124) == 0


def test_small_compressed_video_cannot_bypass_decoded_memory_limit(monkeypatch, tmp_path):
    video = tmp_path / "compressed.mp4"
    video.write_bytes(b"tiny compressed upload")
    monkeypatch.setattr(refs, "probe", lambda path, kind: {
        "width": 7680, "height": 2160, "fps": 120, "has_audio": False,
        "video_seconds": 15, "audio_seconds": None,
    })
    with pytest.raises(ValueError, match="decoded reference memory"):
        refs.grouped_references(video_paths=[video])


def test_decoded_budget_includes_retained_originals_and_normalization_copies(monkeypatch, tmp_path):
    video = tmp_path / "motion.mp4"
    video.write_bytes(b"small")
    metadata = {"kind": "video", "width": 1920, "height": 1080, "fps": 24,
                "has_audio": False, "video_seconds": 5, "audio_seconds": None}
    # One source clip plus normalized output and its temporary stacking copy fits the 2 GiB default.
    raw = 1920 * 1080 * 120 * 3
    normalized = 1344 * 768 * 120 * 3
    assert refs.decoded_reference_bytes([metadata]) == max(2 * raw, raw + 2 * normalized)
    assert refs.decoded_reference_bytes([metadata]) < 2 * 1024**3
    assert refs.decoded_reference_bytes([metadata, metadata]) > 2 * 1024**3
    monkeypatch.setattr(refs, "probe", lambda path, kind: {key: value for key, value in metadata.items() if key != "kind"})
    assert len(refs.grouped_references(video_paths=[video])) == 1
    with pytest.raises(ValueError, match="fewer references"):
        refs.grouped_references(video_paths=[video, video])


def test_image_normalization_and_custom_decoded_budget(monkeypatch, image_file):
    entry = {"kind": "image", "width": 64, "height": 64}
    # Upscaling a tiny image to the mandatory 2048px short edge also needs host RAM.
    expected = 64 * 64 * 3 + 2 * 2048 * 2048 * 3
    assert refs.decoded_reference_bytes([entry]) == expected
    monkeypatch.setattr(refs, "MAX_DECODED_BYTES", expected - 1)
    with pytest.raises(ValueError, match="decoded reference memory"):
        refs.grouped_references([image_file])


def test_independent_audio_limit_does_not_count_video_soundtracks_twice(monkeypatch, tmp_path):
    video, audio = tmp_path / "clip.mp4", tmp_path / "voice.wav"
    video.write_bytes(b"clip")
    audio.write_bytes(b"audio")
    monkeypatch.setattr(refs, "probe", lambda path, kind: {
        "width": 64, "height": 64, "fps": 24, "has_audio": True,
        "video_seconds": 5 if kind == "video" else None, "audio_seconds": 15 if kind == "audio" else 5,
    })
    # The published per-modality limits refer to input files. Video soundtracks still get labels and audio rows.
    result = refs.grouped_references(audio_paths=[audio], video_paths=[video])
    assert [entry["labels"] for entry in result] == [["<Audio 1>"], ["<Audio 2>", "<Video 1>"]]


def test_build_shared_pipeline_never_loads_models_and_preserves_identity(monkeypatch):
    names = ("transformer", "vae", "audio_vae", "scheduler", "audio_scheduler", "image_processor", "video_processor")
    base = SimpleNamespace(**{name: object() for name in names})
    calls = []

    class Pipeline:
        def load_components(self, *args, **kwargs):
            pytest.fail("Shared reference setup must never load/download weights")

        def update_components(self, **kwargs):
            calls.append(set(kwargs))
            self.__dict__.update(kwargs)

    class Blocks:
        def init_pipeline(self, model_repo):
            assert model_repo == "test/model"
            return Pipeline()

    monkeypatch.setitem(sys.modules, "h3_split_blocks", SimpleNamespace(MiniMaxH3Ref2VAGeneratorBlocks=Blocks))
    pipeline = refs.build_shared_reference_pipeline(base, "test/model")
    assert pipeline.transformer_ref is base.transformer
    assert not hasattr(pipeline, "transformer")
    for name in names[1:]:
        assert getattr(pipeline, name) is getattr(base, name)
    assert calls == [{"transformer_ref", *names[1:]}]
    del base.vae
    with pytest.raises(ValueError, match="missing loaded"):
        refs.build_shared_reference_pipeline(base, "test/model")


def test_build_references_decodes_each_kind_in_order(monkeypatch):
    calls = []

    def reference_class(kind):
        return SimpleNamespace(from_file=lambda path: calls.append((kind, path)) or (kind, path))

    module = SimpleNamespace(MiniMaxH3ImageReference=reference_class("image"),
                             MiniMaxH3VideoReference=reference_class("video"),
                             MiniMaxH3AudioReference=reference_class("audio"))
    monkeypatch.setitem(sys.modules, "diffusers.modular_pipelines.minimax_h3", module)
    inputs = [{"kind": "audio", "path": "voice.wav"}, {"kind": "video", "path": "clip.mp4"}]
    assert refs.build_references(inputs) == [("audio", "voice.wav"), ("video", "clip.mp4")]
    assert calls == [("audio", "voice.wav"), ("video", "clip.mp4")]


def test_real_diffusers_shared_factory_without_downloads(monkeypatch, tmp_path):
    """Optional integration: the pinned library registers actual components without fetching model weights."""
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    import json
    import torch
    import huggingface_hub
    from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
    from diffusers.modular_pipelines.modular_pipeline import ModularPipeline
    from h3_split_blocks import MiniMaxH3GeneratorBlocks

    def forbidden(*args, **kwargs):
        pytest.fail("The integration fixture and shared factory must not download or load pretrained weights")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", forbidden)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", forbidden)
    monkeypatch.setattr(ModularPipeline, "load_components", forbidden)
    (tmp_path / "modular_model_index.json").write_text(json.dumps({
        "_class_name": "MiniMaxH3ModularPipeline", "_blocks_class_name": "MiniMaxH3Blocks",
    }), encoding="utf-8")
    base = MiniMaxH3GeneratorBlocks().init_pipeline(str(tmp_path))
    transformer = MiniMaxH3Transformer3DModel(
        num_attention_heads=2, attention_head_dim=16, hidden_size=32, num_layers=1, num_refiner_layers=1,
        ffn_dim=64, text_dim=16, freq_dim=8, time_embed_hidden_dim=32, time_embed_dim=16, rope_freq_dim=2,
    ).eval()
    transformer.set_attention_backend("native")
    # The factory only registers/reuses VAEs; decoding is outside this test. Keep those two fixtures tiny.
    base.update_components(transformer=transformer, vae=torch.nn.Linear(1, 1), audio_vae=torch.nn.Linear(1, 1),
                           scheduler=MiniMaxH3Scheduler(shift=12), audio_scheduler=MiniMaxH3Scheduler(shift=3))
    shared = refs.build_shared_reference_pipeline(base, str(tmp_path))
    assert shared.transformer_ref is transformer
    assert shared.null_component_names == []
    for name in ("vae", "audio_vae", "scheduler", "audio_scheduler", "image_processor", "video_processor"):
        assert getattr(shared, name) is getattr(base, name)
    assert "transformer_ref" in shared.component_names
    assert "transformer" not in shared.component_names
    assert all(parameter.device.type == "cpu" for parameter in transformer.parameters())

    # Exercise the real model's mixed packed layout with reference rows at 0.999/1.0 and generated rows on
    # separate video/audio schedules. This validates the shared architecture's call shapes, not video quality.
    with torch.no_grad():
        video, audio = shared.transformer_ref(
            hidden_states=torch.randn(1, 2, 24 * 4), audio_hidden_states=torch.randn(1, 3, 32),
            encoder_hidden_states=torch.randn(1, 1, 16), timestep=torch.tensor([0.1, 0.2, 0.999, 1.0]),
            timestep_indices=torch.tensor([2, 3, 3, 0, 1, 1]), token_tags=torch.tensor([0, 2, 1, 0, 2, 2]),
            position_ids=torch.zeros(6, 3, dtype=torch.float64), video_indices=torch.tensor([0, 3]),
            audio_indices=torch.tensor([1, 4, 5]), text_indices=torch.tensor([2]), return_dict=False,
        )
    assert video.shape == (1, 2, 96)
    assert audio.shape == (1, 3, 32)
    assert torch.isfinite(video).all() and torch.isfinite(audio).all()
