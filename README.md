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

## Checkpoint Stack (`lilcheaty/MiniMax-H3-NVFP4`)

| Component | File | Disk Size | Precision & Notes |
|---|---|---:|---|
| FL2VA / T2VA DiT | `minimax_h3_fl2va_pruned_nvfp4.safetensors` | 12.53 GB | 4-bit NVFP4 blocks (`blocks.0..49`), BF16/FP16 `token_refiner`, FP32 projections/AdaLN curves |
| Ref2VA DiT *(lazy)* | `minimax_h3_ref2va_pruned_nvfp4.safetensors` | 12.53 GB | Downloaded on demand on first `mode="reference"` request (or `H3_PRELOAD_REF2VA=1`) |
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

## Quick Start (Google Colab & Kaggle)

```bash
git clone https://github.com/ha466/MiniMax-H3-NVFP4-Studio.git
cd MiniMax-H3-NVFP4-Studio
pip install -r requirements.txt

# Optional on Google Colab G4 (SM 12.0 + CUDA >= 13.0) for native W4A4 kernels:
pip install -r requirements-blackwell.txt

# 1. Optional: prefetch compact NVFP4 checkpoints (~34.03 GB; add --include-ref2va for 46.56 GB)
python colab_kaggle_launch.py --prefetch-only

# 2. Launch Gradio Studio (auto-enables --share on Colab/Kaggle)
python colab_kaggle_launch.py --share

# 3. Or run headless single-video generation without opening the UI
python colab_kaggle_launch.py --prompt "A rain-slicked neon street at night, footsteps and distant jazz" --lora lightx --steps 6 --output out.mp4
```

### Kaggle / Colab Notebook Cell

```python
!git clone https://github.com/ha466/MiniMax-H3-NVFP4-Studio.git
%cd MiniMax-H3-NVFP4-Studio
!pip install -q -r requirements.txt
!python colab_kaggle_launch.py --share
```

On Hugging Face Spaces, `app.py` detects ZeroGPU via `h3_compat` and applies `@spaces.GPU` cleanly while passing straight through on Kaggle, Colab, Linux, and Windows.

## Repository Architecture

| File | Responsibility |
|---|---|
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

## Verification

Run frontend checks, NVFP4 unit/mocked-hardware suites, and Space contract tests:
```bash
node --test tests/test_frontend_studio.mjs
python -m pytest -q tests/test_nvfp4_ops.py tests/test_nvfp4_transformer_and_ref2va.py tests/test_h3_lora_nvfp4.py tests/test_vae_and_conditioner_loaders.py tests/test_runtime_profiles.py
python -m pytest -q tests/test_app_contract.py tests/test_generation_modes.py tests/test_h3_reference.py tests/test_h3_lora.py tests/test_h3_custom_lora.py tests/test_h3_aoti.py tests/test_h3_dmad.py
```

## Credits

- Upstream Space & Studio UI: [`baka999/MiniMax-H3-Turbo-Lora-UNCENSORED`](https://huggingface.co/spaces/baka999/MiniMax-H3-Turbo-Lora-UNCENSORED)
- 4-bit NVFP4 & compact VAE weights: [`lilcheaty/MiniMax-H3-NVFP4`](https://huggingface.co/lilcheaty/MiniMax-H3-NVFP4)
- Base model & Diffusers integration: [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3)
