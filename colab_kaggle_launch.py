"""CLI launcher for MiniMax-H3 NVFP4 on Google Colab, Kaggle, and local GPUs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys

PROFILE_CHOICES = ("auto", "kaggle_t4x2", "colab_l4", "colab_a100_40", "colab_a100_80", "colab_g4")
CONDITIONER_CHOICES = ("auto", "local", "remote")
QUANT_CHOICES = ("auto", "nvfp4", "fp8", "q4", "q8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch MiniMax-H3 4-bit (NVFP4) Gradio Studio or run headless video generation."
    )
    parser.add_argument(
        "--prefetch-only",
        action="store_true",
        help="Download required NVFP4 weights and config snapshots, print paths, and exit.",
    )
    parser.add_argument(
        "--include-ref2va",
        action="store_true",
        help="Also download the Ref2VA DiT checkpoint matching the selected precision during prefetch/startup.",
    )
    parser.add_argument(
        "--quant",
        choices=QUANT_CHOICES,
        default=os.environ.get("H3_QUANT", "auto"),
        help="DiT quantization: auto (>=70 GiB single GPU -> fp8/Q8, else nvfp4/Q4), nvfp4/q4, or fp8/q8.",
    )
    parser.add_argument(
        "--profile",
        choices=PROFILE_CHOICES,
        default=os.environ.get("H3_PROFILE", "auto"),
        help="Hardware residency/split profile override (default: auto).",
    )
    parser.add_argument(
        "--conditioner",
        choices=CONDITIONER_CHOICES,
        default=os.environ.get("H3_CONDITIONER_MODE", "auto"),
        help="Conditioner backend: local Qwen3-VL AWQ+NVFP4 or remote Space (default: auto).",
    )
    parser.add_argument("--port", type=int, default=7860, help="Gradio server port (default: 7860).")
    parser.add_argument(
        "--share",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable Gradio share link (default: auto-enabled on Colab/Kaggle).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Run headless single-video generation for this prompt without launching Gradio.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="out.mp4",
        help="Output MP4 path when `--prompt` is given (default: out.mp4).",
    )
    parser.add_argument(
        "--canvas",
        type=str,
        default="960x544 · 16:9 fast",
        help="Canvas preset label for headless generation.",
    )
    parser.add_argument("--duration", type=float, default=5.0, help="Target duration in seconds (2–14).")
    parser.add_argument("--steps", type=int, default=6, help="Sampling steps (2–40).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--lora", type=str, default="", help="Turbo LoRA: larry, larry_v4, lightx, dmad, or off.")
    parser.add_argument("--image", type=str, default=None, help="Optional first keyframe path.")
    parser.add_argument("--last-image", type=str, default=None, help="Optional last keyframe path.")
    parser.add_argument("--upsample", action="store_true", help="Enable remote prompt upsampling.")
    return parser


def _configure_env(args: argparse.Namespace) -> None:
    os.environ.setdefault("H3_ENGINE", "nvfp4")
    os.environ["H3_PROFILE"] = args.profile
    os.environ["H3_CONDITIONER_MODE"] = args.conditioner
    os.environ["H3_QUANT"] = args.quant
    if args.include_ref2va:
        os.environ["H3_PRELOAD_REF2VA"] = "1"
    if args.share is not None:
        os.environ["H3_GRADIO_SHARE"] = "1" if args.share else "0"
    if args.prefetch_only:
        os.environ["H3_PREFETCH"] = "1"


def _prefetch_weights(profile, include_text_encoder: bool, include_ref2va: bool) -> None:
    import h3_runtime

    model_repo = os.environ.get("H3_MODEL_REPO", h3_runtime.DEFAULT_CONFIG_REPO)
    nvfp4_repo = os.environ.get("H3_NVFP4_REPO", h3_runtime.DEFAULT_NVFP4_REPO)

    cfg_dir = h3_runtime.ensure_config_snapshot(model_repo, include_text_encoder=include_text_encoder)
    print(f"[launch] config snapshot: {cfg_dir}", flush=True)

    dit_repo, dit_file, dit_quant = h3_runtime.resolve_dit_source(profile, "basic", nvfp4_repo=nvfp4_repo)
    print(f"[launch] DiT precision: {dit_quant.upper()} ({dit_repo}/{dit_file})", flush=True)
    targets = [
        (dit_repo, dit_file),
        (nvfp4_repo, "vae/minimax_h3_video_vae_fp16.safetensors"),
        (nvfp4_repo, "vae/minimax_h3_audio_vae_fp32.safetensors"),
    ]
    if include_text_encoder:
        targets.append((nvfp4_repo, "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"))
    if include_ref2va:
        ref_repo, ref_file, _ = h3_runtime.resolve_dit_source(profile, "reference", nvfp4_repo=nvfp4_repo)
        targets.append((ref_repo, ref_file))

    for repo_id, fname in targets:
        local = h3_runtime.resolve_nvfp4_file(repo_id, fname)
        size_gb = os.path.getsize(local) / 1e9 if os.path.isfile(local) else 0.0
        print(f"[launch] ready: {repo_id}/{fname} ({size_gb:.2f} GB) -> {local}", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _configure_env(args)

    import h3_compat
    import h3_runtime

    profile = h3_runtime.detect_hardware_profile(args.profile)
    print(
        f"[launch] {h3_runtime.format_profile_summary(profile)} · "
        f"RAM {profile.host_ram_gib:.1f} GiB · VRAM {profile.total_vram_gib:.1f} GiB",
        flush=True,
    )

    if args.prefetch_only:
        _prefetch_weights(
            profile,
            include_text_encoder=(args.conditioner != "remote"),
            include_ref2va=args.include_ref2va,
        )
        print("[launch] prefetch complete.", flush=True)
        return 0

    import app

    err = app.load_models()
    if err:
        print(f"[launch] model load failed: {err}", file=sys.stderr, flush=True)
        return 1

    if args.prompt is not None:
        result, report, refined = app.generate(
            prompt=args.prompt,
            image_path=args.image,
            last_image_path=args.last_image,
            canvas=args.canvas,
            duration=args.duration,
            steps=args.steps,
            seed=args.seed,
            upsample=args.upsample,
            lora=args.lora,
        )
        out_path = Path(args.output).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result.path, out_path)
        print(f"[launch] report: {report}", flush=True)
        if refined:
            print(f"[launch] refined prompt: {refined}", flush=True)
        print(f"[launch] saved video: {out_path}", flush=True)
        return 0

    share = args.share if args.share is not None else h3_compat.should_share_gradio()
    if os.environ.get("H3_AGENT_API", "1").strip().lower() not in ("0", "f", "false", "no", "off"):
        auth_state = "Bearer auth via H3_API_KEY" if os.environ.get("H3_API_KEY", "").strip() else "OPEN (set H3_API_KEY!)"
        print(
            f"[launch] agent endpoints on the same URL: POST /mcp · GET /v1/models · POST /v1/videos · auth={auth_state}",
            flush=True,
        )
        if share:
            print(
                "[launch] append /mcp or /v1/videos to the printed https://*.gradio.live URL once live.",
                flush=True,
            )
    print(f"[launch] starting Gradio UI on 0.0.0.0:{args.port} (share={share})", flush=True)
    app.app.launch(
        show_error=True,
        allowed_paths=[app.OUTPUT_DIR],
        server_name="0.0.0.0",
        server_port=args.port,
        share=share,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
