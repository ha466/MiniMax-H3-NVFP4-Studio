---
title: MiniMax H3 Turbo LoRA
emoji: 🎬
colorFrom: purple
colorTo: indigo
sdk: gradio
sdk_version: 6.20.0
app_file: app.py
pinned: true
short_description: Video generation with a synchronized soundtrack
suggested_hardware: zero-a10g
---

# MiniMax-H3 — video and synchronized audio across two Spaces

This Space generates video and its soundtrack using the public
[`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) checkpoint. The transformer runs in
**bfloat16 without quantization**; the video and audio VAEs stay in **float32**. The latter is intentional:
the released autoencoders declare `_keep_in_fp32_modules`, and forcing the audio VAE to bf16 affected volume in
the original deployment's tests.

The local pipeline contains the transformer, two VAEs and schedulers. A remote
[`qwen3vl-conditioner`](https://huggingface.co/spaces/multimodalart/qwen3vl-conditioner) Space produces the text and
image embeddings for **every request**, including when prompt upsampling is disabled. Prompts and uploaded
keyframes are therefore sent to that service; cloning this repository does not create an offline application.

## Generation and API

The studio supports text-to-video/audio and generation with an optional first and/or last keyframe. Outputs are
an MP4 with synchronized audio, a timing/settings report, and the rewritten prompt when requested.

| Setting | Current behavior |
|---|---|
| Canvas | 16 presets; default `960x544 · 16:9 fast` |
| Aspect ratios | Landscape, portrait, square, 4:3, 3:4 and 21:9; the exact labels come from `/studio-config` |
| Duration slider | 2–14 seconds, default 5 seconds |
| Output frame rate | 24 fps |
| Output frame count | Rounded up to `17 * n + 5`; requested 2 / 5 / 14 seconds become 2.333 / 5.167 / 14.375 seconds |
| Sampling steps | Slider 2–40; default Larry LoRA starts at 6 |
| Prompt upsampling | Optional remote prompt rewrite, not video upscaling |
| Negative prompt / CFG | No controls exposed by this application |

The app lowers the upstream pipeline's five-second minimum to permit short clips. Slider bounds describe the UI;
API clients must still submit values supported by the pipeline and conditioner. Uploaded keyframes are center
cropped to a supported aspect ratio. The backend can adjust the selected canvas to fit an image, and processing a
last frame can change it again.

`index.html` is a custom frontend served by `gradio.Server`. `@app.api(name="generate")` retains Gradio's queue,
SSE events, concurrency handling, ZeroGPU bookings and `gradio_client` compatibility. The custom routes are
`/status` and **`/studio-config`**. Gradio owns `/config`; replacing it would break client discovery. The single
`app.launch()` listens on `0.0.0.0:7860`, shows errors and allows Gradio to serve files from `OUTPUT_DIR`.

The `/generate` API accepts `lora="larry"`, `"larry_v4"`, `"lightx"` or `"off"`. An explicit selection takes
precedence over the legacy `use_lora` boolean. With `lora=""`, `use_lora=True` selects `larry` and `False` selects
`off`, preserving older clients. An unknown explicit name is an error. API calls keep the supplied `steps` value;
the frontend reads each loaded adapter's suggested steps and display name from `/studio-config`, and updates the
step slider both on initial load and when switching adapters.

## Turbo LoRAs

The original Larry adapter remains the default. The additional v4 checkpoint is a separate selectable adapter,
so existing API calls and startup defaults keep their previous selection.

| API value | Source | Suggested steps |
|---|---|---|
| `larry` | [`larryvrh/MiniMax-H3-Turbo-Lora`](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora), `minimax_h3_turbo_4step_ema_ckpt850.safetensors` | 6 |
| `larry_v4` | Same repository, `minimax_h3_turbo_v4_step600_ema.safetensors` | 6 (model card recommends 6–8) |
| `lightx` | [`lightx2v/Minimax-h3-Turbo`](https://huggingface.co/lightx2v/Minimax-h3-Turbo), `minimax_h3_fl2v_turbo_4step_v0.1.safetensors` | 4 |
| `off` | Unmodified base transformer | 28 |

These are starting points, not quality or speed guarantees. Check the respective model cards when choosing
strength, steps and input type. LoRA acceleration reduces the number of denoising steps; it does not reduce the
base model's weight footprint.

`h3_lora.py` converts Larry's reference-model keys to the diffusers layout, including fused QKV splitting,
SwiGLU gate/value reordering and the shared AdaLN layout. LightX uses native diffusers keys and its `alpha / rank`
scale. Adapters are merged into the live parameters so AoTI can see them without runtime LoRA wrapper modules.

Switches rebuild affected parameters from the immutable original base plus the selected adapter's delta,
computed in float32 and cast to the parameter dtype. They no longer subtract a rounded previous update.
Selecting `off` restores the original stored values bit for bit as long as the parameter dtype has not changed;
this app keeps its transformer in BF16. Repeated switches do not accumulate rounding drift.

At initialization, the loader retains references to the original CPU tensors, normally backed by the downloaded
safetensors files, and clones each affected live parameter once to separate it from that base. Subsequent
switches use in-place copies, preserving the live storage used by compiled blocks. If initialization receives
GPU parameters, it copies the base to CPU instead and keeps the existing GPU storage. The three default adapters
together target 363 weights, whose original BF16 storage totals approximately **61.603 GiB**; their low-rank
factors total approximately **2.74 GiB**.

For memory-mapped weights, keeping the original references avoids a separate anonymous CPU allocation for the
entire base and does not write a second checkpoint. The original file-backed pages can be reclaimed by the OS,
but the live CPU clones, pages in use, factors and temporary delta computation still consume memory. If a loader
materializes ordinary CPU tensors instead of mappings, retaining the base requires that additional CPU storage.
Switching therefore has real memory, computation and transfer costs; it is not a free pointer swap.

A process-local lock covers the complete `_generate` operation, including adapter switching and inference.
Concurrent calls in the same process cannot change weights while another request is using them; this protection
does not rely on Gradio's default queue concurrency.

## Placement, downloads and GPU bookings

The split avoids downloading the full model into one Space. The original deployment recorded these sizes:

| Service | Components | Download | Resident model weights |
|---|---|---|---|
| Conditioner | `text_encoder/`, `tokenizer/`, `processor/` | About 66.7 GB | About 62.15 GiB bf16 |
| This generator | `transformer/`, `vae/`, `audio_vae/` | About 77.3 GB | About 61.73 GiB bf16 + 10.43 GiB float32 |

These totals exclude LoRA factors, the base/live-storage separation used for switching, activations, compiled
packages and other process overhead. They are not a current peak-memory or disk-capacity guarantee. The code has
no small-GPU quantization path; enabling offload does not by itself establish that a machine has enough RAM or VRAM.

`import spaces` precedes CUDA initialization so model loading can happen at startup. Default placement is
**`pack`**: only the transformer is moved to the ZeroGPU startup CUDA placeholder and packed; the float32 VAEs
move on the first GPU call. Packing every component previously exceeded the original deployment's 150 GB disk
quota because packing needs another on-disk representation.

Retained base mappings keep the original transformer shards alive: the Spaces 0.51.3 pack cleanup cannot reclaim
those files after packing. Plan for approximately **77.3 GB** of original model downloads plus **66.3 GB** of
packed transformer data plus **2.94 GB** of the three adapters, before package caches, outputs and other files.
That is about **146.5 GB** before overhead, very close to a 150 GB quota. The base strategy avoids writing another
checkpoint but does not promise lower disk usage or that this configuration fits every Space. Check the actual
storage quota, startup RAM and peak usage for the selected placement and adapter set.

`lazy` moves the whole pipeline on the first GPU call. `offload` delegates placement to
`ComponentsManager.enable_auto_cpu_offload`; the app also arms hooks for direct VAE `decode()` calls. Their
performance and memory costs differ. Startup loading and remote conditioning happen outside this Space's GPU
booking. Placement, adapter switching, denoising and decoding happen within `_generate`'s booking; MP4 encoding
happens afterwards.

The `@spaces.GPU` duration is calculated by `get_duration()` from canvas size, aligned frame count, keyframes and
step count, with decode/placement margins and a 60-second minimum. Loaded adapters add a switch allowance:
`max(60, ceil(1.5 * startup_merge_seconds + base_bytes / 2e9 + 15))`, or 120 seconds when startup selected `off`
and no merge was measured. Every request with adapters reserves this margin because the parent process cannot
reliably infer which adapter a GPU worker holds. `H3_LORA_SWITCH_SECONDS` can override the margin with a finite,
non-negative number of seconds. It affects the requested GPU booking and therefore quota availability.
There is no `H3_GPU_DURATION` setting in the current app. These are scheduling estimates, especially sensitive
to placement, storage, CPU speed and whether AoTI is active; they do not guarantee a completion time.

## Optional AoTI compilation

AoTI is **off by default**. Set `H3_AOTI=1` to request the compiled transformer blocks from
[`multimodalart/minimax-h3-aoti`](https://huggingface.co/multimodalart/minimax-h3-aoti). The default artifact key is
`bf16/torch2.11/sm120/dynamic`; the transformer's precision, Torch version, GPU architecture and shape settings
must match the package. The loader falls back to eager execution when CUDA is unavailable, the key mismatches,
the loader is missing or the package cannot be fetched. This is not a portable package for arbitrary GPUs.

The package contains a reusable transformer block graph and binds each block's live weights. The loader refreshes
bindings when parameter/buffer storage or versions change, and LoRA switches explicitly invalidate cached
bindings while preserving parameter storage. The status line distinguishes a package ready for its first call,
successful compiled execution, eager fallback and runtime errors. Dynamic sequence support still depends on the
exported shape bounds and `H3_AOTI_TEMB_ROWS` matching the artifact.

The export/build helpers in `h3_aoti.py` are inherited from a wider project. `export_block()` imports `h3_core`,
which **is not included in this repository**, and expects its full-pipeline interfaces. Loading a published
package is supported here; exporting a new one requires that additional integration and compatible GPU tooling.

## How the pipeline is split

The upstream modular pipeline follows this sequence:

```text
before_encode -> text_encoder -> vae_encoder -> denoise -> after_denoise -> decode
```

`h3_split_blocks.py` removes the `text_encoder` stage from the generator. Its absent component declarations mean
`load_components()` fetches the generator components without `text_encoder/` or `transformer_ref/`. The generator
instead receives `prompt_embeds` and `text_token_tags` as inputs. The conditioner sends those tensors in a
safetensors file with resolved `height`, `width` and `num_frames` metadata and a plan. Both sides must agree on
canvas labels and image preparation.

## Space variables

| Variable | Default | Meaning |
|---|---|---|
| `H3_MODEL_REPO` | `MiniMaxAI/MiniMax-H3` | Diffusers-layout checkpoint. |
| `H3_CONDITIONER` | `multimodalart/qwen3vl-conditioner` | Remote encoding Space. |
| `H3_PLACEMENT` | `pack` | Pack the transformer at startup; `lazy` moves the full pipeline on demand; `offload` enables automatic CPU offload. |
| `H3_ATTENTION` | `_native_cudnn` | Transformer attention backend; speed and support depend on hardware and software. |
| `H3_GPU_SIZE` | `xlarge` | Requested ZeroGPU allocation size. |
| `H3_LORA` | `minimax_h3_turbo_4step_ema_ckpt850.safetensors` | Original Larry file; `off` skips this adapter only. |
| `H3_LORA_REPO` | `larryvrh/MiniMax-H3-Turbo-Lora` | Shared repository for the original Larry and v4 checkpoints. |
| `H3_LORA_STRENGTH` | `1.0` | Original Larry adapter strength. |
| `H3_LORA_V4` | `minimax_h3_turbo_v4_step600_ema.safetensors` | Larry v4 file; `off` skips this adapter only. |
| `H3_LORA_V4_STRENGTH` | `1.0` | Larry v4 adapter strength. |
| `H3_LIGHTX` | `on` | Set `off` to skip LightX. |
| `H3_LIGHTX_REPO` | `lightx2v/Minimax-h3-Turbo` | LightX repository. |
| `H3_LIGHTX_FILE` | `minimax_h3_fl2v_turbo_4step_v0.1.safetensors` | LightX checkpoint. |
| `H3_LORA_DEFAULT` | `larry` | Startup selection among loaded adapters or `off`. |
| `H3_LORA_SWITCH_SECONDS` | Estimated from startup merge | Optional non-negative GPU booking margin for adapter switching; see above. |
| `H3_AOTI` | `0` | Set `1` to request compiled blocks. |
| `H3_AOTI_REPO` | `multimodalart/minimax-h3-aoti` | Compiled artifact repository. |
| `H3_AOTI_REPO_TYPE` | `model` | Hub repository type for artifacts. |
| `H3_AOTI_KEY` | `bf16/torch2.11/sm120/dynamic` | Required artifact key. |
| `H3_AOTI_SHAPE` | `dynamic` | Shape component of the runtime artifact key. |
| `H3_AOTI_TEMB_ROWS` | `4` | Padded timestep rows; must match the compiled artifact. |

## Quota and secrets

The generator extracts the incoming **`x-ip-token`** header from Gradio's request and explicitly forwards it to a
per-request conditioner client. This attributes the remote booking to the caller when the token is present;
automatic `LocalContext` forwarding was not reliable in Server mode. With no token, the cached public client
falls back to the Space pod IP and its shared quota. Quota availability and limits depend on Hugging Face.

The default checkpoints and conditioner are public, so inference does not require an additional repository
secret. Uploading a compiled artifact with the developer helper requires `HF_TOKEN` with appropriate access.

## Dependencies and build

`requirements.txt` pins Torch 2.11.0, Transformers 5.8.0 and Gradio 6.20.0. Hugging Face's Gradio Space builder
**supplies the `spaces` version**; do not add a conflicting exact pin to `requirements.txt`. `packages.txt` uses
LF line endings so the builder reads `ffmpeg` as a valid Debian package name.

The pipeline depends on a pinned diffusers revision,
[`665f578278365ea4a3318cb8c9b66ce6c01204b9`](https://github.com/huggingface/diffusers/commit/665f578278365ea4a3318cb8c9b66ce6c01204b9),
from [huggingface/diffusers#14371](https://github.com/huggingface/diffusers/pull/14371). These wrappers use that
revision's modular-pipeline internals. Recheck `h3_split_blocks.py`, LoRA conversion and AoTI compatibility before
upgrading; the moving PR head is not automatically compatible.

The CPU regression tests use small tensors and mock the compiled loader; they do not download model weights.
With Torch, safetensors and pytest installed, run `python -m pytest -q tests`. They cover exact LoRA restoration,
retained safetensors mappings, adapter loading, AoTI binding refresh, API configuration and generation locking.
Real CUDA/AoTI package compatibility and full-model resource usage still need deployment validation.

## Historical measurements from the original author

The following results predate the current adapter-switching changes and are retained as context. They have not
been rerun on this fork and do not establish current startup time, peak host RAM, speed or a speed advantage over
other deployments.

An `rtx-pro-6000` Job used an RTX PRO 6000 Blackwell (`sm120`, reported 95.0 GiB), 1344×768, 124 frames, 30 steps,
bf16 transformer, float32 VAEs, cuDNN attention and resident model weights:

| Measurement | Historical result |
|---|---|
| `load_components` with warm Xet cache | 43 s |
| Initial `.to("cuda")` | 10 s |
| Resident model weights | 72.16 GiB |
| Denoise + decode | 317 s, reported 10.58 s/step |
| Peak CUDA allocated / reserved | 78.54 / 85.37 GiB |
| Output | H.264 1344×768, 24 fps, 5.167 s, stereo AAC at 32 kHz |

Historical eager/AoTI step comparisons on that GPU family were 10.20/9.73 seconds at 768×1344, 6.46/5.88 at
640×1152 and 4.02/3.58 at 544×960. Those graph/hardware-specific observations do not guarantee the same savings
with another package, adapter or request. Older Space measurements used `lazy` placement and a different startup
path; they should not be used as timings for the current default `pack` deployment.
