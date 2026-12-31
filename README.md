---
title: MiniMax H3 NVFP4 Studio
emoji: 🎬
colorFrom: purple
colorTo: indigo
sdk: gradio
sdk_version: 6.20.0
app_file: app.py
pinned: true
short_description: 4-bit NVFP4 MiniMax-H3 multi-GPU video + audio studio
suggested_hardware: zero-a10g
---

# MiniMax-H3 NVFP4 Studio

4-bit quantized, multi-GPU, and CPU/disk-offloaded port of the [`baka999/MiniMax-H3-Turbo-Lora-UNCENSORED`](https://huggingface.co/spaces/baka999/MiniMax-H3-Turbo-Lora-UNCENSORED) Hugging Face Space backed by [`lilcheaty/MiniMax-H3-NVFP4`](https://huggingface.co/lilcheaty/MiniMax-H3-NVFP4).

Replaces the unquantized 77.3 GB BF16 DiT + 66.7 GB Qwen3-VL stack from `MiniMaxAI/MiniMax-H3` with the **34.03 GB** compact 4-bit FL2VA stack (**46.56 GB** with lazy Ref2VA), while fetching only lightweight JSON/tokenizer/processor configs (`<15 MB`) from `MiniMaxAI/MiniMax-H3`.

## Screenshots

> Captured with Obscura against a dummy preview backend (no model weights loaded).

### Studio Ready (Basic / Keyframes)
![MiniMax-H3 Studio Ready](docs/screenshots/studio-desktop.png)

### Mixed References Mode
![MiniMax-H3 Studio Mixed References](docs/screenshots/studio-reference-lora.png)

### Active Generation, Shot Settings & Real-Time Live Logs
![MiniMax-H3 Studio Live Logs](docs/screenshots/studio-generating-logs.png)

## Checkpoint Stack (`lilcheaty/MiniMax-H3-NVFP4`)

| Component | File | Disk Size | Precision & Notes |
|---|---|---:|---|
| FL2VA / T2VA DiT *(Q8 auto ≥70 GiB)* | `Comfy-Org/MiniMax-H3` · `diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors` | 21.0 GB | 8-bit `float8_e4m3fn` scaled DiT auto-selected on high-VRAM single GPUs (e.g. A100 80 GB, RTX PRO 6000 95 GB) |
| Ref2VA DiT *(Q8 auto ≥70 GiB, lazy)* | `Comfy-Org/MiniMax-H3` · `diffusion_models/minimax_h3_ref2va_pruned_fp8_scaled.safetensors` | 21.0 GB | Downloaded on demand on first `mode="reference"` request (or `H3_PRELOAD_REF2VA=1`) |
| FL2VA / T2VA DiT *(Q4 <70 GiB)* | `minimax_h3_fl2va_pruned_nvfp4.safetensors` | 12.53 GB | 4-bit NVFP4 blocks (`blocks.0..49`), BF16/FP16 `token_refiner`, FP32 projections/AdaLN curves |
| Ref2VA DiT *(Q4 <70 GiB, lazy)* | `minimax_h3_ref2va_pruned_nvfp4.safetensors` | 12.53 GB | Downloaded on demand on first `mode="reference"` request (or `H3_PRELOAD_REF2VA=1`) |
| Local Qwen3-VL 32B | `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15.69 GB | 50-layer truncated NVFP4-AWQ + INT8 `embed_tokens` + BF16/FP16 vision tower |
| Video VAE | `vae/minimax_h3_video_vae_fp16.safetensors` | 5.21 GB | FP32 `encoder` + `quant_conv` + ViT `norm1/2`, FP16 `decoder` ViT with tiling & CPU chunk streaming |
| Audio VAE | `vae/minimax_h3_audio_vae_fp32.safetensors` | 0.61 GB | Weight-norm-folded **strict `float32`** (prevents BF16/FP16 volume collapse) |

## Supported GPU Profiles & Residency

| Profile | Target Hardware | Compute / Attention | Residency & Split Strategy |
|---|---|---|---|
| `kaggle_t4x2` | Kaggle `2 × Tesla T4` (`16 GB` each, SM 7.5, `~29 GB` RAM) | `float16`, `_native_efficient` | Dual-GPU pipeline split (`qwen@layer 25`, `dit@block 22`), `mlp_chunk_tokens=16384`, `vae_tile_size=256`, disk-backed phase eviction (`< 10.5 GiB` peak host RAM) |
| `colab_l4` | Colab `1 × L4` (`24 GB` VRAM, SM 8.9, `~53 GB` RAM) | `bfloat16`, `_native_cudnn` | CPU-resident stage swap (1 DiT in RAM at a time), `mlp_chunk_tokens=24576`, `vae_tile_size=384`, CPU-streamed decode |
| `colab_a100_40` | Colab `1 × A100 40 GB` (SM 8.0, `~83 GB` RAM) | `bfloat16`, `_native_cudnn` | DiT + Video/Audio VAEs GPU-resident (`~17.4 GiB`); Qwen3-VL CPU-swapped |
| `colab_a100_80` | Colab `1 × A100 80 GB` (SM 8.0, `~167 GB` RAM) | `bfloat16`, `_native_cudnn` | Full GPU residency (`Qwen3-VL + DiT + VAEs`) |
| `colab_g4` | Colab `1 × RTX PRO 6000 Blackwell` (`96 GB`, SM 12.0, `~177 GB` RAM) | `bfloat16`, `_native_cudnn` + native W4A4 (`CUDA >= 13`) | Full GPU residency; native `comfy_kitchen` W4A4 + optional `H3_SOL_ATTN=1` |

On **T4, L4, and A100** (or Blackwell on CUDA 12.x), `h3_nvfp4_ops.py` executes a **zero-PTX bitwise E2M1 + FP8 E4M3FN Triton dequantizer** (with pure-PyTorch fallback) over load-time unswizzled `weight_scale`, avoiding SM 100 inline PTX crashes.

## Quick Start with `uv` (Single-Command Clone, Install & Share)

`uv` installs dependencies significantly faster than `pip` and manages the environment automatically via [`launch_uv.sh`](launch_uv.sh) (plus [`pyproject.toml`](pyproject.toml)).

### One-shot Linux VPS / GPU Server (clones, installs with `uv`, generates `H3_API_KEY`, shares UI + `/mcp` + `/v1/videos`)

```bash
(command -v uv >/dev/null || (curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH")) \
  && { [ -d MiniMax-H3-NVFP4-Studio ] || git clone https://github.com/ha466/MiniMax-H3-NVFP4-Studio.git; } \
  && cd MiniMax-H3-NVFP4-Studio \
  && bash launch_uv.sh --share
```

### One-Cell Google Colab / Kaggle Notebook

```python
!bash -lc '(command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh -s -- -q) && export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH" && { [ -d MiniMax-H3-NVFP4-Studio ] || git clone https://github.com/ha466/MiniMax-H3-NVFP4-Studio.git; } && cd MiniMax-H3-NVFP4-Studio && bash launch_uv.sh --system --share'
```

> Add `--blackwell` on Colab G4 / RTX PRO 6000 (SM 12.0 + CUDA ≥ 13.0) to install `requirements-blackwell.txt` via `uv`. On restarts, pass `--skip-install` to launch immediately.

### Manual `uv` Commands

```bash
git clone https://github.com/ha466/MiniMax-H3-NVFP4-Studio.git
cd MiniMax-H3-NVFP4-Studio
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt

# Optional on Google Colab G4 (SM 12.0 + CUDA >= 13.0) for native W4A4 kernels:
uv pip install --python .venv/bin/python -r requirements-blackwell.txt

# 1. Optional: prefetch compact NVFP4 checkpoints (~34.03 GB; add --include-ref2va for 46.56 GB)
.venv/bin/python colab_kaggle_launch.py --prefetch-only

# 2. Launch Gradio Studio + /mcp + /v1/videos with a public Gradio share tunnel
bash launch_uv.sh --skip-install --share

# 3. Or run headless single-video generation without opening the UI
.venv/bin/python colab_kaggle_launch.py --prompt "A rain-slicked neon street at night, footsteps and distant jazz" --lora lightx --steps 6 --output out.mp4
```

On Hugging Face Spaces, `app.py` detects ZeroGPU via `h3_compat` and applies `@spaces.GPU` cleanly while passing straight through on Kaggle, Colab, Linux, and Windows.

## Repository Architecture

| File | Responsibility |
|---|---|
| `h3_agent_api.py` | Streamable HTTP MCP (`/mcp`), OpenAI-compatible `/v1/videos` API, FIFO job queue, SSRF checks, Bearer auth, tunnel-aware URLs |
| `launch_uv.sh`, `pyproject.toml` | One-shot `uv` installer/launcher (`.venv` on VPS, `--system` on Colab/Kaggle, auto `H3_API_KEY` on `--share`) and `uv` project manifest |
| `app.py` | FastAPI / Gradio server, `/status`, `/studio-config`, `/generate`, `/inspect_lora`, `/reference_plan`, staged NVFP4 execution + legacy `bf16` fallback |
| `colab_kaggle_launch.py` | CLI launcher for Colab/Kaggle with `--prefetch-only`, `--profile`, `--share`, and headless `--prompt` generation |
| `h3_compat.py` | ZeroGPU gating (`@gpu_task`), Colab/Kaggle detection, `ncii_guard` Linux gating, cross-platform RAM probe |
| `h3_runtime.py` | Hardware auto-detection (`HardwareProfile`), `MiniMaxAI/MiniMax-H3` config-only snapshot, `StageSwapManager` phase eviction & CPU swap |
| `h3_nvfp4_ops.py` | Portable zero-PTX Triton / `E2M1_LUT` dequantizer, scale unswizzler, split-half RoPE, `H3Linear` (NVFP4 + AWQ + LoRA branches), `H3AdaLN` |
| `h3_nvfp4.py` | Pruned 50-layer `H3NVFP4Transformer` (`cuda:0`/`cuda:1` block split, multi-discontinuity Ref2VA fix, chunked `H3MLP`, `H3StepCache`) |
| `h3_local_conditioner.py` | Truncated layer-50 Qwen3-VL NVFP4-AWQ conditioner, INT8 `QuantizedEmbedding`, layer-25 T4 2× split keeping `deepstack` on `cuda:0` |
| `h3_vae_loader.py` | `load_video_vae_fp16` (CompVis key conversion, FP32 encoder/norms + FP16 decoder ViT, CPU chunk streaming) & `load_audio_vae_fp32` (`remove_weight_norm`) |
| `h3_lora_nvfp4.py`, `h3_lora.py`, `h3_custom_lora.py` | Device-pinned activation-space LoRA stack (`larry`, `larry_v4`, `lightx`, `dmad`, ≤4 custom LoRAs), `egrid` AdaLN support, lazy reload |
| `h3_split_blocks.py`, `h3_reference.py`, `h3_dmad.py` | Modular pipeline stage blocks, multimodal reference validation/packing, and 4-step DMAD sampler |

## Generation Modes, Turbo LoRAs & Custom LoRAs

- **Basic (`mode="basic"`)**: Text-to-video+audio (`t2va`) or optional first/last keyframe conditioning (`fl2va`), 2–14 seconds snapped to `17 * n + 5` frames at 24 fps, 2–40 steps, 16 canvas presets.
- **Multimodal References (`mode="reference"`)**: Up to 9 images, 3 videos, and 3 independent audio clips (max 12 files, 128 MiB/file, 384 MiB total, order: images → audio → videos) addressed via `<Picture i>`, `<Audio j>`, `<Video k>`. Uses `minimax_h3_ref2va_pruned_nvfp4.safetensors` loaded lazily on demand.
- **Turbo LoRAs** (applied in **activation space** via `h3_lora_nvfp4.py` across `cuda:0`/`cuda:1` without mutating quantized weights):
  - `larry` (`larryvrh/MiniMax-H3-Turbo-Lora`, `ckpt850 EMA`, 6 steps, AdaLN `h3_silu_temb_grid.safetensors`)
  - `larry_v4` (`minimax_h3_turbo_v4_step600_ema.safetensors`, 6 steps, default)
  - `lightx` (`lightx2v/Minimax-h3-Turbo`, v0.1/v1.3 Diffusers & Comfy formats, 4 steps)
  - `dmad` (`ZhengmingYu/DMAD`, mixed `.lora.down/up` + `.lora_A/B`, 4 steps with `DMADScheduler` shifts 12/2)
  - `off` (base model, 28 steps)
- **Custom LoRAs** (`custom_loras` JSON list, up to 4 adapters, strength `[-2, 2]`): Supports Diffusers/PEFT `lora_A/B(.default)`, Kohya `lora_down/up`, Diffusers `lora.down/up`, and Comfy `qkv_proj`/`mlp.fc1` formats with automatic SwiGLU row reordering only on Diffusers `ff.net.0.proj`.
- **Prompt Upsampling (`upsample=True`)**: Truncated local Qwen3-VL lacks layers `50..63` + `lm_head`, so `upsample=True` (or `H3_CONDITIONER_MODE=remote`) routes to `H3_CONDITIONER` (`multimodalart/qwen3vl-conditioner`). Keep `upsample=False` for offline local conditioning.

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `H3_ENGINE` | `nvfp4` | `nvfp4` (4-bit staged) or `bf16` (legacy unquantized) |
| `H3_NVFP4_REPO` | `lilcheaty/MiniMax-H3-NVFP4` | 4-bit DiT, AWQ Qwen3-VL, and compact VAE repository |
| `H3_QUANT` | `auto` | `auto` (≥70 GiB single GPU → `fp8`/Q8, else `nvfp4`/Q4), `nvfp4`/`q4`, or `fp8`/`q8` |
| `H3_FP8_REPO` | `Comfy-Org/MiniMax-H3` | Source repository for `pruned_fp8_scaled` 8-bit DiT checkpoints |
| `H3_FP8_MIN_VRAM_GIB` | `70.0` | Primary-GPU VRAM threshold (GiB) for auto-selecting 8-bit FP8 |
| `H3_MODEL_REPO` | `MiniMaxAI/MiniMax-H3` | Config/tokenizer snapshot source (`<15 MB` in `nvfp4` mode) |
| `H3_PROFILE` | `auto` | `auto`, `kaggle_t4x2`, `colab_l4`, `colab_a100_40`, `colab_a100_80`, `colab_g4`, `cpu` |
| `H3_CONDITIONER_MODE` | `auto` | `auto` / `local` (Qwen3-VL NVFP4-AWQ) or `remote` (`H3_CONDITIONER` Space) |
| `H3_CONDITIONER` | `multimodalart/qwen3vl-conditioner` | Remote conditioner Space (used when `upsample=True` or `remote` mode) |
| `H3_PRELOAD_REF2VA` | `0` | Set `1` to prefetch `minimax_h3_ref2va_pruned_nvfp4.safetensors` at startup |
| `H3_PREFETCH` | `1` | Set `0` to skip startup file prefetching |
| `H3_LAZY_LOAD` | `0` | Set `1` to defer weight loading until first `/status` or `generate()` call |
| `H3_EVICT_ON_PHASE_EXIT` | Auto (`ram < 44 GiB`) | Evict finished phase weights from host RAM between stages |
| `H3_MLP_CHUNK_TOKENS` | Profile default | Sequence chunk limit in `H3MLP` (`16384` T4, `24576` L4, `0` A100/G4) |
| `H3_VAE_TILE_SIZE` | Profile default | Video VAE spatial tile size (`256` T4, `384` L4, `512` A100/G4) |
| `H3_VAE_CPU_STREAM` | Auto (`vram <= 26 GiB`) | Stream finalized decoded video chunks directly to CPU RAM |
| `H3_CACHE_DIT` | `0` | Enable `H3StepCache` F1B0 step caching for non-Turbo multi-step runs |
| `H3_SOL_ATTN` | `0` | Enable `comfy_kitchen.sol_attn` on Blackwell (`seq_len >= 24576`, `step >= 10`) |
| `H3_CONDITIONER_NATIVE_NVFP4` | `0` | Opt-in W4A4 GEMM for Qwen3-VL on Blackwell (default honors `full_precision_matrix_mult`) |
| `H3_LORA_DEFAULT` | `larry_v4` | Startup Turbo LoRA (`larry`, `larry_v4`, `lightx`, `dmad`, `off`) |
| `H3_GRADIO_SHARE` | Auto on Colab/Kaggle | Force `1` or `0` for Gradio public tunnel link in `colab_kaggle_launch.py` |
| `H3_NCII_GUARD` | `0` | Set `1` on Linux Spaces to enable `ncii_guard` subprocess |
| `H3_DISABLE_SPACES` | `0` | Force disabling ZeroGPU `@spaces.GPU` wrapper |
| `H3_AGENT_API` | `1` | Set `0` to disable `/mcp` and `/v1/*` agent endpoints |
| `H3_API_KEY` | unset | Bearer token required for `/mcp` and `/v1/*` when set |
| `H3_PUBLIC_BASE_URL` | auto | External HTTPS base URL for returned `content_url` links behind a reverse proxy |
| `H3_MAX_QUEUED_JOBS` | `16` | Maximum queued jobs waiting behind the active GPU job |
| `H3_JOB_HISTORY_LIMIT` | `100` | Maximum job metadata records persisted in `OUTPUT_DIR/agent_jobs.json` |
| `H3_ALLOW_REMOTE_MEDIA_URLS` | `1` | Set `0` to disallow fetching external `http(s)` keyframe/reference URLs |
| `H3_ALLOW_PRIVATE_MEDIA_URLS` | `0` | Keep `0` on public hosts (SSRF protection blocks private/loopback/link-local IPs) |
| `H3_PUBLIC_LOGS` | `1` | Set `0` to require `H3_API_KEY` Bearer auth on `GET /logs` |
| `H3_LOG_CAPTURE` | `1` | Set `0` to disable teeing `stdout`/`stderr` into the live log ring buffer |
| `H3_LOG_BUFFER_LINES` | `400` | Maximum recent log lines retained in memory for `GET /logs` |

## Agent Access: MCP & OpenAI-Compatible API

Alongside the Studio UI (`/`), `h3_agent_api.py` mounts both a Streamable HTTP MCP server and an OpenAI-compatible Video API on port `7860`, sharing one FIFO worker queue so agent calls and UI requests serialize safely on `_MODEL_LOCK`.

- **MCP (Streamable HTTP JSON-RPC 2.0):** `POST /mcp` (`GET` → `405`, `DELETE` → `204`)
  - Tools: `get_status`, `list_options`, `create_video_job`, `get_video_job`, `list_video_jobs`, `cancel_video_job`, `inspect_lora`
  - Async by default (avoids client timeouts); pass `wait_seconds` (up to `300`) to long-poll.
- **OpenAI-Compatible Video API:**
  - `GET /v1/models`
  - `POST /v1/videos` (JSON or `multipart/form-data` with `input_reference`; accepts `prompt`, `size` or `canvas`, `seconds` or `duration`, `steps`, `seed`, `lora`, `upsample`, `mode`, keyframes/references, `custom_loras`)
  - `GET /v1/videos`, `GET /v1/videos/{video_id}`, `GET /v1/videos/{video_id}/content`, `DELETE /v1/videos/{video_id}`

### Tunnel & VPS Hosting Notes

- **Quick testing / Colab / Kaggle (`--share`):** Gradio's `frpc` tunnel forwards `/`, `/mcp`, and `/v1/*` on one `https://<random>.gradio.live` link (best-effort up to ~1 week, rotates on restart). `launch_uv.sh --share` automatically generates `H3_API_KEY` if unset and prints it at startup, and `h3_agent_api.py` auto-detects `X-Forwarded-Proto`, `X-Forwarded-Host`, `*.gradio.live`, and `app.share_url` when building `content_url`.
- **Persistent GPU VPS:** Prefer HTTPS via Caddy, Nginx, Cloudflare Tunnel, or Tailscale in front of port `7860` instead of Gradio's shared relay, and set `H3_API_KEY` explicitly:

```bash
export H3_API_KEY="replace-with-a-long-random-secret"
export H3_PUBLIC_BASE_URL="https://video.example.com"
bash launch_uv.sh --no-share
```

### MCP Client Config Example

```json
{
  "mcpServers": {
    "minimax-h3": {
      "url": "https://video.example.com/mcp",
      "headers": {
        "Authorization": "Bearer replace-with-a-long-random-secret"
      }
    }
  }
}
```

### OpenAI-Compatible API Example (`curl`)

```bash
# 1. Queue a video job
curl -sS https://video.example.com/v1/videos \
  -H "Authorization: Bearer $H3_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"minimax-h3","prompt":"A rain-slicked neon street at night, footsteps and distant jazz","size":"960x544","seconds":"5","lora":"larry_v4","steps":6}'

# 2. Poll until status == "completed"
curl -sS https://video.example.com/v1/videos/vid_... -H "Authorization: Bearer $H3_API_KEY"

# 3. Download MP4
curl -L https://video.example.com/v1/videos/vid_.../content \
  -H "Authorization: Bearer $H3_API_KEY" -o out.mp4
```

## Verification

Run frontend checks, NVFP4 unit/mocked-hardware suites, and Space contract tests:
```bash
node --test tests/test_frontend_studio.mjs
python -m pytest -q tests/test_agent_api.py
python -m pytest -q tests/test_nvfp4_ops.py tests/test_nvfp4_transformer_and_ref2va.py tests/test_h3_lora_nvfp4.py tests/test_vae_and_conditioner_loaders.py tests/test_runtime_profiles.py
python -m pytest -q tests/test_app_contract.py tests/test_generation_modes.py tests/test_h3_reference.py tests/test_h3_lora.py tests/test_h3_custom_lora.py tests/test_h3_aoti.py tests/test_h3_dmad.py
```

## Credits

- Upstream Space & Studio UI: [`baka999/MiniMax-H3-Turbo-Lora-UNCENSORED`](https://huggingface.co/spaces/baka999/MiniMax-H3-Turbo-Lora-UNCENSORED)
- 4-bit NVFP4 & compact VAE weights: [`lilcheaty/MiniMax-H3-NVFP4`](https://huggingface.co/lilcheaty/MiniMax-H3-NVFP4)
- Base model & Diffusers integration: [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3)
