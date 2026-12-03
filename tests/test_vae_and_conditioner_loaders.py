"""Verification tests for Video VAE FP16/FP32 loader, Audio VAE weight-norm removal, and Local Qwen3-VL conditioner."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_local_conditioner import LocalH3Conditioner, QuantizedEmbedding, load_local_conditioner
from h3_nvfp4_ops import to_blocked_u8
from h3_runtime import detect_hardware_profile
from h3_vae_loader import (
    DEFAULT_AUDIO_VAE_CONFIG,
    DEFAULT_VIDEO_VAE_CONFIG,
    convert_video_vae_key,
    decode_video_latents,
    load_audio_vae_fp32,
    load_video_vae_fp16,
)


class _TinyVideoEncoderBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(ch, ch, 1)
        self.norm = nn.GroupNorm(4, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.norm(x))


class _TinyVideoEncoder(nn.Module):
    def __init__(self, ch: int = 8) -> None:
        super().__init__()
        self.down_blocks = nn.ModuleList([
            nn.ModuleDict({
                "resnets": nn.ModuleList([
                    nn.ModuleDict({
                        "conv1": nn.Conv3d(3, ch, 1),
                        "conv_shortcut": nn.Conv3d(3, ch, 1),
                    })
                ]),
                "downsamplers": nn.ModuleList([nn.ModuleDict({"conv": nn.Conv3d(ch, ch, 1)})]),
            })
        ])
        self.out_conv = nn.Conv3d(ch, 48, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.down_blocks[0]["resnets"][0]
        h = r["conv1"](x) + r["conv_shortcut"](x)
        h = self.down_blocks[0]["downsamplers"][0]["conv"](h)
        return self.out_conv(h)


class _TinyVideoDecoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int) -> None:
        super().__init__()
        inner = heads * head_dim
        self.norm1 = nn.RMSNorm(dim, eps=1e-5)
        self.norm2 = nn.RMSNorm(dim, eps=1e-5)
        self.attn = nn.Module()
        self.attn.to_q = nn.Linear(dim, inner)
        self.attn.to_k = nn.Linear(dim, inner)
        self.attn.to_v = nn.Linear(dim, inner)
        self.attn.to_out = nn.ModuleList([nn.Linear(inner, dim)])
        self.ff = nn.Module()
        self.ff.net = nn.ModuleList([
            nn.ModuleDict({"proj": nn.Linear(dim, 2 * dim)}),
            nn.Identity(),
            nn.Linear(dim, dim),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mirrors `AutoencoderKLMiniMaxH3`: calls `norm1/2(hidden_states.float())`.
        n1 = self.norm1(x.float()).to(x.dtype)
        q, k, v = self.attn.to_q(n1), self.attn.to_k(n1), self.attn.to_v(n1)
        h = x + self.attn.to_out[0](q + k + v)
        n2 = self.norm2(h.float()).to(h.dtype)
        proj = self.ff.net[0]["proj"](n2)
        up, gate = proj.chunk(2, dim=-1)
        return h + self.ff.net[2](F.silu(gate) * up)


class _TinyVideoVAE(nn.Module):
    def __init__(self, **cfg) -> None:
        super().__init__()
        self.config = SimpleNamespace(**cfg)
        self.spatial_compression_ratio = 16
        self.temporal_compression_ratio = 4
        self.frame_pre_padding = (-cfg["clip_length"]) % self.temporal_compression_ratio
        self.tokens_chunk_size = math.ceil(cfg["clip_length"] / self.temporal_compression_ratio)
        self.token_overlap = (-cfg["token_drop"]) % self.tokens_chunk_size
        self.frame_overlap = max(self.token_overlap * self.temporal_compression_ratio - self.frame_pre_padding, 0)
        self.use_tiling = False
        self.tiling_args = None

        dim = cfg["decoder_num_attention_heads"] * cfg["decoder_attention_head_dim"]
        self.encoder = _TinyVideoEncoder()
        self.quant_conv = nn.Conv3d(48, 48, 1)
        self.post_quant_conv = nn.Conv3d(24, dim, 1)
        self.decoder = nn.Module()
        self.decoder.proj_in = nn.Linear(dim, dim)
        self.decoder.transformer_blocks = nn.ModuleList([
            _TinyVideoDecoderBlock(dim, cfg["decoder_num_attention_heads"], cfg["decoder_attention_head_dim"])
        ])
        self.decoder.rope = nn.Module()
        self.decoder.rope.register_buffer("inv_freq", torch.empty(4), persistent=False)

    def enable_tiling(self, **kwargs) -> None:
        self.use_tiling = True
        self.tiling_args = kwargs

    def _blend(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int) -> torch.Tensor:
        blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
        pos = torch.arange(blend_extent, device=b.device, dtype=b.dtype)
        shape = [1] * a.ndim
        shape[dim] = blend_extent
        wa = (1 - pos / blend_extent).view(shape)
        wb = (pos / blend_extent).view(shape)
        sa = [slice(None)] * a.ndim
        sa[dim] = slice(-blend_extent, None)
        sb = [slice(None)] * b.ndim
        sb[dim] = slice(0, blend_extent)
        blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
        if blend_extent == b.shape[dim]:
            return blended
        sr = [slice(None)] * b.ndim
        sr[dim] = slice(blend_extent, None)
        return torch.cat([blended, b[tuple(sr)]], dim=dim)

    def _decode_clip(self, z: torch.Tensor) -> torch.Tensor:
        h = self.post_quant_conv(z)
        b, c, t, hh, ww = h.shape
        seq = self.decoder.proj_in(h.permute(0, 2, 3, 4, 1).reshape(b, t * hh * ww, c))
        seq = self.decoder.transformer_blocks[0](seq)
        out_frames = t * self.temporal_compression_ratio
        return seq.reshape(b, t, hh, ww, c)[:, :, :, :, :3].permute(0, 4, 1, 2, 3).repeat_interleave(
            self.temporal_compression_ratio, dim=2
        )[:, :, :out_frames]

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        if z.shape[2] == 1:
            return self._decode_clip(z)[:, :, self.frame_pre_padding :]
        tokens_chunk_size = self.tokens_chunk_size
        token_drop = self.config.token_drop
        temporal_ratio = self.temporal_compression_ratio
        chunk_num_frames = tokens_chunk_size * temporal_ratio
        num_tokens = z.shape[2] + token_drop
        pad_tokens = (-num_tokens) % tokens_chunk_size
        num_chunks = (num_tokens + pad_tokens) // tokens_chunk_size - int(token_drop > 0)
        if pad_tokens > 0:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
        chunks, overlap = [], None
        for i in range(num_chunks):
            start = i * tokens_chunk_size
            clip = self._decode_clip(z[:, :, start : start + tokens_chunk_size + self.token_overlap])
            for j in range(int(token_drop > 0) + 1):
                fs = j * chunk_num_frames
                chunk = clip[:, :, fs : fs + chunk_num_frames][:, :, self.frame_pre_padding :]
                if j == 0:
                    if overlap is not None:
                        chunk = self._blend(overlap, chunk, self.frame_overlap, dim=-3)
                    chunks.append(chunk)
                else:
                    overlap = chunk
        if overlap is not None:
            chunks.append(overlap)
        dec = torch.cat(chunks, dim=2)
        if pad_tokens > 0:
            intra_tail = self.config.clip_length % temporal_ratio
            nbp = z.shape[2] - pad_tokens
            pf = sum(intra_tail if intra_tail and (nbp + k) % tokens_chunk_size == 0 else temporal_ratio for k in range(pad_tokens))
            dec = dec[:, :, :-pf]
        return dec

    def encode(self, x: torch.Tensor, return_dict: bool = True):
        moments = self.quant_conv(self.encoder(x))
        return (moments,) if not return_dict else SimpleNamespace(latent_dist=moments)

    def decode(self, z: torch.Tensor, return_dict: bool = True):
        dec = self._decode(z)
        return (dec,) if not return_dict else SimpleNamespace(sample=dec)


def test_video_vae_fp16_conversion_precision_pin_and_cpu_stream_decode(tmp_path):
    heads, head_dim = 4, 8
    dim = heads * head_dim
    cfg_dir = tmp_path / "cfg"
    (cfg_dir / "vae").mkdir(parents=True)
    vae_cfg = {
        **DEFAULT_VIDEO_VAE_CONFIG,
        "decoder_num_layers": 1,
        "decoder_num_attention_heads": heads,
        "decoder_attention_head_dim": head_dim,
    }
    (cfg_dir / "vae" / "config.json").write_text(json.dumps(vae_cfg), encoding="utf-8")

    # Build CompVis-layout FP16 safetensors with interleaved QKV, [gate; up] w1, mask_token, and metadata.
    ref_model = _TinyVideoVAE(**vae_cfg)
    raw_tensors: dict[str, torch.Tensor] = {}
    for k, v in ref_model.state_dict().items():
        if k.startswith("encoder.down_blocks.0."):
            src_k = "encoder.down.0." + k.removeprefix("encoder.down_blocks.0.")
            src_k = src_k.replace("resnets.", "block.", 1).replace("conv_shortcut.", "nin_shortcut.", 1).replace("downsamplers.0.", "downsample.", 1)
            raw_tensors[src_k] = v.half()
        elif k.startswith("decoder.proj_in."):
            raw_tensors[k.replace("decoder.proj_in.", "decoder.x_embedder.")] = v.half()
        elif ".attn.to_q." in k:
            prefix, suffix = k.split(".attn.to_q.", 1)
            q = ref_model.state_dict()[f"{prefix}.attn.to_q.{suffix}"].half()
            kk = ref_model.state_dict()[f"{prefix}.attn.to_k.{suffix}"].half()
            vv = ref_model.state_dict()[f"{prefix}.attn.to_v.{suffix}"].half()
            qh = q.reshape(heads, head_dim, *q.shape[1:])
            kh = kk.reshape(heads, head_dim, *kk.shape[1:])
            vh = vv.reshape(heads, head_dim, *vv.shape[1:])
            raw_tensors[f"{prefix}.attn.to_qkv.{suffix}"] = torch.cat((qh, kh, vh), dim=1).reshape(heads * 3 * head_dim, *q.shape[1:]).contiguous()
        elif ".attn.to_k." in k or ".attn.to_v." in k:
            continue
        elif ".attn.to_out.0." in k:
            raw_tensors[k.replace(".attn.to_out.0.", ".attn.to_out.")] = v.half()
        elif ".ff.net.0.proj." in k:
            up, gate = v.chunk(2, dim=0)
            raw_tensors[k.replace(".ff.net.0.proj.", ".ff.w1.")] = torch.cat((gate, up), dim=0).half()
        elif ".ff.net.2." in k:
            raw_tensors[k.replace(".ff.net.2.", ".ff.w2.")] = v.half()
        else:
            raw_tensors[k] = v.half()

    raw_tensors["decoder.mask_token"] = torch.zeros(1, dim, dtype=torch.float16)
    custom_mean = [0.25] * 24
    custom_std = [1.5] * 24
    meta = {"minimax_h3_video_vae": json.dumps({"latents_mean": custom_mean, "latents_std": custom_std, "vae_clip_length": 17, "vae_token_drop": 3})}

    ckpt = tmp_path / "video_vae_fp16.safetensors"
    save_file(raw_tensors, str(ckpt), metadata=meta)

    t4_prof = detect_hardware_profile("cpu", cuda_available=False, ram_gib=29.0)
    vae = load_video_vae_fp16(
        str(ckpt),
        config_dir=str(cfg_dir),
        device="cpu",
        profile=t4_prof,
        vae_cls=_TinyVideoVAE,
        stream_to_cpu=True,
    )

    # Check metadata & parameter precision pinning.
    assert vae.config.latents_mean == tuple(custom_mean)
    assert vae.config.latents_std == tuple(custom_std)
    assert vae.encoder.out_conv.weight.dtype == torch.float32
    assert vae.quant_conv.weight.dtype == torch.float32
    assert vae.decoder.transformer_blocks[0].norm1.weight.dtype == torch.float32
    assert vae.decoder.transformer_blocks[0].norm2.weight.dtype == torch.float32
    assert vae.decoder.proj_in.weight.dtype == torch.float16
    assert vae.post_quant_conv.weight.dtype == torch.float16
    assert vae.decoder.rope.inv_freq.dtype == torch.float32
    assert vae.use_tiling is True

    # Verify interleaved QKV and SwiGLU w1 conversion roundtrip.
    converted_qkv = dict(convert_video_vae_key(
        "decoder.transformer_blocks.0.attn.to_qkv.weight",
        raw_tensors["decoder.transformer_blocks.0.attn.to_qkv.weight"],
        vae_cfg,
    ))
    assert torch.equal(converted_qkv["decoder.transformer_blocks.0.attn.to_q.weight"], ref_model.state_dict()["decoder.transformer_blocks.0.attn.to_q.weight"].half())
    assert torch.equal(converted_qkv["decoder.transformer_blocks.0.attn.to_k.weight"], ref_model.state_dict()["decoder.transformer_blocks.0.attn.to_k.weight"].half())
    assert torch.equal(converted_qkv["decoder.transformer_blocks.0.attn.to_v.weight"], ref_model.state_dict()["decoder.transformer_blocks.0.attn.to_v.weight"].half())

    # FP32 pixels into FP16-loaded VAE (with FP32 encoder + safe wrappers) must not raise dtype errors!
    pixels_fp32 = torch.randn(1, 3, 1, 8, 8, dtype=torch.float32)
    moments = vae.encode(pixels_fp32, return_dict=False)[0]
    assert moments.shape == (1, 48, 1, 8, 8) and moments.dtype == torch.float32

    # Multi-chunk decode with pad_tokens > 0 streams to CPU and reverts ImageNet pixel scaling cleanly.
    latents = torch.randn(1, 24, 9, 4, 4, dtype=torch.float32)
    out_streamed = decode_video_latents(vae, latents, output_type="pt", device="cpu")
    vae._stream_decode_to_cpu = False
    out_unstreamed = decode_video_latents(vae, latents, output_type="pt", device="cpu")
    assert out_streamed.device.type == "cpu" and out_streamed.shape == out_unstreamed.shape
    assert torch.allclose(out_streamed, out_unstreamed, atol=1e-4, rtol=1e-4)


class _TinyAudioVAE(nn.Module):
    def __init__(self, **cfg) -> None:
        super().__init__()
        self.config = SimpleNamespace(**cfg)
        self.conv = torch.nn.utils.weight_norm(nn.Conv1d(32, 32, 1))
        self.deconv = torch.nn.utils.weight_norm(nn.ConvTranspose1d(32, 1, 2, stride=2))
        self.register_buffer("filter", torch.ones(1, 1, 3, dtype=torch.float32))

    def decode(self, z: torch.Tensor, return_dict: bool = True):
        out = self.deconv(self.conv(z))
        return (out,) if not return_dict else SimpleNamespace(sample=out)


def test_audio_vae_fp32_removes_weight_norm_and_enforces_strict_fp32(tmp_path):
    cfg_dir = tmp_path / "cfg"
    (cfg_dir / "audio_vae").mkdir(parents=True)
    (cfg_dir / "audio_vae" / "config.json").write_text(json.dumps(DEFAULT_AUDIO_VAE_CONFIG), encoding="utf-8")

    # Construct folded state_dict (has_weight_g=False, pure `.weight` / `.bias`).
    folded_state = {
        "conv.weight": torch.randn(32, 32, 1, dtype=torch.float32),
        "conv.bias": torch.zeros(32, dtype=torch.float32),
        "deconv.weight": torch.randn(32, 1, 2, dtype=torch.float32),
        "deconv.bias": torch.zeros(1, dtype=torch.float32),
        "filter": torch.ones(1, 1, 3, dtype=torch.float32),
    }
    meta = {
        "minimax_h3_audio_vae": json.dumps({
            "latents_mean": [0.1] * 32,
            "latents_std": [1.2] * 32,
            "sampling_rate": 32000,
            "latent_channels": 32,
        })
    }
    ckpt = tmp_path / "audio_vae_fp32.safetensors"
    save_file(folded_state, str(ckpt), metadata=meta)

    audio_vae = load_audio_vae_fp32(
        str(ckpt),
        config_dir=str(cfg_dir),
        device="cpu",
        audio_vae_cls=_TinyAudioVAE,
    )
    assert not hasattr(audio_vae.conv, "weight_g")
    assert not hasattr(audio_vae.deconv, "weight_v")
    assert all(p.dtype == torch.float32 for p in audio_vae.parameters())
    assert all(b.dtype == torch.float32 for b in audio_vae.buffers())
    assert audio_vae.config.latents_mean == [0.1] * 32
    out = audio_vae.decode(torch.randn(2, 32, 5, dtype=torch.float32), return_dict=False)[0]
    assert out.shape == (2, 1, 10) and out.dtype == torch.float32


def test_local_qwen3vl_conditioner_int8_embed_awq_prequant_and_layer_split(tmp_path):
    from transformers import Qwen3VLConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    num_layers = 4
    hidden_size, inter_size, heads, kv_heads, head_dim, vocab = 32, 64, 4, 2, 8, 64
    cfg = Qwen3VLConfig(
        text_config={
            "hidden_size": hidden_size,
            "intermediate_size": inter_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "rope_scaling": {"mrope_section": [2, 1, 1]},
        },
        vision_config={
            "depth": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": hidden_size,
            "deepstack_visual_indexes": [0, 1],
            "in_channels": 3,
            "patch_size": 8,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
        },
    )
    ref_qwen = Qwen3VLModel(cfg)
    raw: dict[str, torch.Tensor] = {}

    for k, v in ref_qwen.visual.state_dict().items():
        raw[f"visual.{k}"] = v.to(torch.bfloat16)

    embed_i8 = torch.randint(-64, 64, (vocab, hidden_size), dtype=torch.int8)
    embed_scale = torch.linspace(0.01, 0.05, vocab, dtype=torch.float32).unsqueeze(1)
    raw["model.embed_tokens.weight"] = embed_i8
    raw["model.embed_tokens.weight_scale"] = embed_scale
    raw["model.embed_tokens.comfy_quant"] = torch.tensor(
        list(json.dumps({"format": "int8_tensorwise"}).encode("utf-8")), dtype=torch.uint8
    )

    for i in range(num_layers):
        pfx = f"model.layers.{i}"
        raw[f"{pfx}.input_layernorm.weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
        raw[f"{pfx}.post_attention_layernorm.weight"] = torch.ones(hidden_size, dtype=torch.bfloat16)
        raw[f"{pfx}.self_attn.q_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        raw[f"{pfx}.self_attn.k_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)

        specs = [
            ("self_attn.q_proj", heads * head_dim, hidden_size, False),
            ("self_attn.k_proj", kv_heads * head_dim, hidden_size, False),
            ("self_attn.v_proj", kv_heads * head_dim, hidden_size, False),
            ("self_attn.o_proj", hidden_size, heads * head_dim, True),
            ("mlp.gate_proj", inter_size, hidden_size, False),
            ("mlp.up_proj", inter_size, hidden_size, False),
            ("mlp.down_proj", hidden_size, inter_size, True),
        ]
        for sub, out_f, in_f, has_pqs in specs:
            raw[f"{pfx}.{sub}.weight"] = torch.randint(0, 256, (out_f, in_f // 2), dtype=torch.uint8)
            raw[f"{pfx}.{sub}.weight_scale"] = to_blocked_u8(torch.full((out_f, in_f // 16), 0x38, dtype=torch.uint8)).view(torch.float8_e4m3fn)
            raw[f"{pfx}.{sub}.weight_scale_2"] = torch.tensor(0.02, dtype=torch.float32)
            raw[f"{pfx}.{sub}.comfy_quant"] = torch.tensor(
                list(json.dumps({"format": "nvfp4", "full_precision_matrix_mult": True}).encode("utf-8")), dtype=torch.uint8
            )
            if has_pqs:
                raw[f"{pfx}.{sub}.pre_quant_scale"] = torch.full((in_f,), 0.75, dtype=torch.bfloat16)

    ckpt = tmp_path / "qwen3vl_tiny_nvfp4.safetensors"
    save_file(raw, str(ckpt))

    fake_tok = SimpleNamespace(convert_tokens_to_ids=lambda tok: 1)
    fake_proc = SimpleNamespace(tokenizer=fake_tok, create_mm_token_type_ids=lambda ids: [[0] * len(ids[0])])
    prof = detect_hardware_profile("cpu", cuda_available=False, ram_gib=29.0)

    cond, tok, proc = load_local_conditioner(
        "unused/repo",
        safetensors_path=str(ckpt),
        profile=prof,
        config_override=cfg,
        processor_override=fake_proc,
    )
    assert isinstance(cond, LocalH3Conditioner)
    assert isinstance(cond.model.core.language_model.norm, nn.Identity)
    assert cond.config.text_config.num_hidden_layers == num_layers + 1
    assert cond.model.core.language_model.layers[0].self_attn.o_proj.pre_quant_scale is not None
    assert cond.model.core.language_model.layers[0].mlp.down_proj.pre_quant_scale is not None
    assert cond.model.core.language_model.layers[0].self_attn.q_proj.pre_quant_scale is None

    # Verify INT8 embedding arithmetic matches int8 * weight_scale in compute_dtype.
    ids = torch.tensor([[1, 5, 9]], dtype=torch.long)
    emb_out = cond.model.core.language_model.embed_tokens(ids)
    expected_emb = embed_i8[ids].to(cond.compute_dtype) * embed_scale[ids].to(cond.compute_dtype)
    assert torch.equal(emb_out, expected_emb)

    # Verify forward returns `hidden_states[num_layers]` with unnormalized output.
    with torch.no_grad():
        out = cond(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True)
    assert len(out.hidden_states) == num_layers + 1
    assert out.hidden_states[num_layers].shape == (1, 3, hidden_size)
    assert torch.isfinite(out.hidden_states[num_layers]).all()

    # Verify split hooks install cleanly on 2-device configuration and survive `.to(dtype)`.
    cond.to_devices((torch.device("cpu"), torch.device("cpu")), split_block=2)
    # With 1 unique device type/index `devs=(cpu, cpu)`, len(devs) == 2 triggers split_layer=2!
    assert cond.split_layer == 2 and len(cond._split_hooks) == 2
    cond.to(torch.float32)  # dtype-only cast must NOT remove split hooks!
    assert len(cond._split_hooks) == 2
    cond.to("cpu")  # explicit device move clears split hooks & sets split_layer=None.
    assert cond.split_layer is None and not cond._split_hooks
