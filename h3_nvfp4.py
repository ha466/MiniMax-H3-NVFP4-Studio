"""NVFP4 MiniMax-H3 Transformer implementation compatible with Diffusers & multi-GPU split."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_compat import env_flag as _env_flag
from h3_nvfp4_ops import (
    H3AdaLN,
    H3Linear,
    H3RMSNorm,
    blackwell_rms_rope_split_half_,
    portable_rms_rope_split_half_,
)
from h3_runtime import HardwareProfile, resolve_nvfp4_file

try:
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerOutput
except Exception:
    @dataclass
    class MiniMaxH3TransformerOutput:
        """Fallback output container matching Diffusers `MiniMaxH3TransformerOutput`."""

        sample: torch.Tensor
        audio_sample: torch.Tensor

        def __getitem__(self, idx: int) -> torch.Tensor:
            return (self.sample, self.audio_sample)[idx]

        def __iter__(self):
            return iter((self.sample, self.audio_sample))


try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except Exception:
    SDPBackend = None  # type: ignore[assignment]
    sdpa_kernel = None  # type: ignore[assignment]

MINIMAX_H3_MODALITY_NUM = 3
_TURBO_LORA_NAMES = frozenset({"larry", "larry_v4", "lightx", "dmad"})


def _sdpa_context(backend_name: str, is_cuda: bool, has_mask: bool):
    if not is_cuda or sdpa_kernel is None or SDPBackend is None:
        return nullcontext()
    if backend_name == "_native_efficient":
        return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
    if backend_name == "_native_cudnn":
        if has_mask:
            return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
        return sdpa_kernel(
            [
                SDPBackend.CUDNN_ATTENTION,
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH,
            ]
        )
    return nullcontext()


def _resolve_sol_attn():
    try:
        import comfy_kitchen as ck

        if hasattr(ck, "sol_attn") and hasattr(ck, "sol_attn_is_available"):
            return ck
    except Exception:
        pass
    return None


class H3RotaryPosEmbed(nn.Module):
    """3-axis rotary position embedding over `(t, h, w)` sequence coordinates."""

    def __init__(self, rope_freq_dim: int = 16, rope_theta: float = 10000.0) -> None:
        super().__init__()
        self.rope_freq_dim = int(rope_freq_dim)
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, 2 * self.rope_freq_dim, 2, dtype=torch.float32) / (2 * self.rope_freq_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=True)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> H3RotaryPosEmbed:
        probe_dev = fn(torch.empty((), dtype=torch.float32, device=self.inv_freq.device)).device
        self._buffers["inv_freq"] = self.inv_freq.to(device=probe_dev, dtype=torch.float32)
        return self

    def load_from_safe_open(self, handle: Any, key: str, device: torch.device | str) -> None:
        self.inv_freq = handle.get_tensor(key).to(device=torch.device(device), dtype=torch.float32)

    def forward(
        self,
        position_ids: torch.Tensor,
        dtype: torch.dtype,
        *,
        as_freqs_cis: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        pos = position_ids.to(device=self.inv_freq.device, dtype=torch.float32)
        freqs = pos.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        angles = freqs.reshape(pos.shape[0], -1)
        cos = angles.cos().to(dtype=dtype)[None, :, None, :]
        sin = angles.sin().to(dtype=dtype)[None, :, None, :]
        if not as_freqs_cis:
            return cos, sin
        freqs_cis = torch.empty((*cos.shape, 2, 2), device=cos.device, dtype=dtype)
        freqs_cis[..., 0, 0] = cos
        freqs_cis[..., 0, 1] = -sin
        freqs_cis[..., 1, 0] = sin
        freqs_cis[..., 1, 1] = cos
        return freqs_cis


class H3Attention(nn.Module):
    """Packed self-attention using contiguous `[q_all; k_all; v_all]` `qkv_proj`."""

    def __init__(
        self,
        hidden_size: int,
        heads: int,
        head_dim: int,
        *,
        qk_norm_eps: float = 1e-5,
        rot_dim: int = 96,
        use_native_nvfp4: bool = False,
        attention_backend: str = "_native_cudnn",
        sol_attn_enabled: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.heads = int(heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.heads * self.head_dim
        self.qk_norm_eps = float(qk_norm_eps)
        self.rot_dim = int(rot_dim)
        self.use_native_nvfp4 = bool(use_native_nvfp4)
        self.attention_backend = attention_backend
        self.sol_attn_enabled = bool(sol_attn_enabled)

        self.qkv_proj = H3Linear(hidden_size, 3 * self.inner_dim, bias=False, use_native_nvfp4=use_native_nvfp4)
        self.q_norm = H3RMSNorm(head_dim, eps=qk_norm_eps)
        self.k_norm = H3RMSNorm(head_dim, eps=qk_norm_eps)
        self.out_proj = H3Linear(self.inner_dim, hidden_size, bias=False, use_native_nvfp4=use_native_nvfp4)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        *,
        step_index: int = 0,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split(self.inner_dim, dim=-1)
        bsz, seq_len, _ = q.shape
        q = q.unflatten(-1, (self.heads, self.head_dim))
        k = k.unflatten(-1, (self.heads, self.head_dim))
        v = v.unflatten(-1, (self.heads, self.head_dim))

        if rotary_emb is not None:
            if (
                self.use_native_nvfp4
                and isinstance(rotary_emb, torch.Tensor)
                and q.is_cuda
            ):
                try:
                    blackwell_rms_rope_split_half_(
                        q,
                        k,
                        rotary_emb,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        epsilon=self.qk_norm_eps,
                        rot_dim=self.rot_dim,
                    )
                except Exception:
                    q, k = portable_rms_rope_split_half_(
                        q,
                        k,
                        rotary_emb,
                        q_weight=self.q_norm.weight,
                        k_weight=self.k_norm.weight,
                        epsilon=self.qk_norm_eps,
                        rot_dim=self.rot_dim,
                    )
            else:
                q, k = portable_rms_rope_split_half_(
                    q,
                    k,
                    rotary_emb,
                    q_weight=self.q_norm.weight,
                    k_weight=self.k_norm.weight,
                    epsilon=self.qk_norm_eps,
                    rot_dim=self.rot_dim,
                )
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.sol_attn_enabled and attention_mask is None and q.is_cuda and seq_len >= 24576 and step_index >= 10:
            ck = _resolve_sol_attn()
            if ck is not None and ck.sol_attn_is_available(q.device):
                attn_out = ck.sol_attn(q, k, v)
                return self.out_proj(attn_out.reshape(bsz, seq_len, self.inner_dim))

        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        mask_4d = attention_mask[None, None, :, :] if attention_mask is not None else None
        with _sdpa_context(self.attention_backend, qt.is_cuda, mask_4d is not None):
            attn_out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask_4d, dropout_p=0.0, is_causal=False)
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, self.inner_dim)
        return self.out_proj(attn_out)


class H3MLP(nn.Module):
    """SwiGLU MLP reading Comfy-layout `[gate; up]` `fc1` with optional sequence chunking."""

    def __init__(
        self,
        hidden_size: int,
        ffn_dim: int,
        *,
        use_native_nvfp4: bool = False,
        chunk_tokens: int = 0,
    ) -> None:
        super().__init__()
        self.chunk_tokens = int(chunk_tokens)
        self.fc1 = H3Linear(hidden_size, 2 * ffn_dim, bias=False, use_native_nvfp4=use_native_nvfp4)
        self.fc2 = H3Linear(ffn_dim, hidden_size, bias=False, use_native_nvfp4=use_native_nvfp4)

    def _run_chunk(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.fc1(x).chunk(2, dim=-1)
        act = F.silu(gate) * up if torch.is_grad_enabled() else F.silu(gate).mul_(up)
        return self.fc2(act)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        chunk = self.chunk_tokens
        seq_len = hidden_states.shape[1]
        if chunk > 0 and seq_len > chunk:
            out = torch.empty_like(hidden_states)
            for start in range(0, seq_len, chunk):
                stop = min(start + chunk, seq_len)
                out[:, start:stop] = self._run_chunk(hidden_states[:, start:stop])
            return out
        return self._run_chunk(hidden_states)


class H3TokenRefinerBlock(nn.Module):
    """Pre-norm text stream refiner block without AdaLN or RoPE."""

    def __init__(
        self,
        hidden_size: int,
        heads: int,
        head_dim: int,
        ffn_dim: int,
        norm_eps: float,
        qk_norm_eps: float,
        attention_backend: str,
    ) -> None:
        super().__init__()
        self.norm1 = H3RMSNorm(hidden_size, eps=norm_eps)
        self.attn = H3Attention(
            hidden_size,
            heads,
            head_dim,
            qk_norm_eps=qk_norm_eps,
            use_native_nvfp4=False,
            attention_backend=attention_backend,
        )
        self.norm2 = H3RMSNorm(hidden_size, eps=norm_eps)
        self.mlp = H3MLP(hidden_size, ffn_dim, use_native_nvfp4=False, chunk_tokens=0)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class H3TokenRefiner(nn.Module):
    """Two-block text stream refiner matching `token_refiner.*` keys."""

    def __init__(
        self,
        hidden_size: int,
        heads: int,
        head_dim: int,
        ffn_dim: int,
        num_layers: int,
        norm_eps: float,
        qk_norm_eps: float,
        final_norm_eps: float,
        attention_backend: str,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                H3TokenRefinerBlock(hidden_size, heads, head_dim, ffn_dim, norm_eps, qk_norm_eps, attention_backend)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = H3RMSNorm(hidden_size, eps=final_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return self.final_norm(hidden_states)


class H3TransformerBlock(nn.Module):
    """Main AdaLN-modulated MiniMax-H3 DiT block."""

    def __init__(
        self,
        hidden_size: int,
        heads: int,
        head_dim: int,
        ffn_dim: int,
        adaln_in_dim: int,
        norm_eps: float,
        qk_norm_eps: float,
        rot_dim: int,
        *,
        use_native_nvfp4: bool,
        attention_backend: str,
        mlp_chunk_tokens: int,
        sol_attn_enabled: bool,
        time_embed_dim: int = 2688,
    ) -> None:
        super().__init__()
        self.norm1 = H3RMSNorm(hidden_size, eps=norm_eps)
        self.attn = H3Attention(
            hidden_size,
            heads,
            head_dim,
            qk_norm_eps=qk_norm_eps,
            rot_dim=rot_dim,
            use_native_nvfp4=use_native_nvfp4,
            attention_backend=attention_backend,
            sol_attn_enabled=sol_attn_enabled,
        )
        self.norm2 = H3RMSNorm(hidden_size, eps=norm_eps)
        self.mlp = H3MLP(
            hidden_size,
            ffn_dim,
            use_native_nvfp4=use_native_nvfp4,
            chunk_tokens=mlp_chunk_tokens,
        )
        self.adaln_proj = H3AdaLN(
            6 * MINIMAX_H3_MODALITY_NUM * hidden_size,
            adaln_in_dim,
            hidden_size,
            lora_in_features=time_embed_dim,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        time_embedding: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        lora_time_embedding: torch.Tensor | None = None,
        step_index: int = 0,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(
            time_embedding,
            output_dtype=hidden_states.dtype,
            lora_time_embedding=lora_time_embedding,
        )

        normed = self.norm1(hidden_states)
        normed = normed * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
        attn_out = self.attn(normed, rotary_emb, attention_mask, step_index=step_index)
        hidden_states = hidden_states + gate_msa.index_select(0, adaln_indices) * attn_out

        normed = self.norm2(hidden_states)
        normed = normed * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
        ff_out = self.mlp(normed)
        return hidden_states + gate_mlp.index_select(0, adaln_indices) * ff_out


class H3FinalLayer(nn.Module):
    """Final AdaLN norm + FP32 video and audio velocity output heads."""

    def __init__(
        self,
        hidden_size: int,
        adaln_in_dim: int,
        video_patch_dim: int,
        audio_in_channels: int,
        eps: float,
        *,
        time_embed_dim: int = 2688,
    ) -> None:
        super().__init__()
        self.norm = H3RMSNorm(hidden_size, eps=eps)
        self.adaln_proj = H3AdaLN(
            2 * hidden_size,
            adaln_in_dim,
            hidden_size,
            lora_in_features=time_embed_dim,
        )
        self.video_out = H3Linear(hidden_size, video_patch_dim, bias=True, upcast_fp32=True)
        self.audio_out = H3Linear(hidden_size, audio_in_channels, bias=True, upcast_fp32=True)

    def _modulate(
        self,
        rows: torch.Tensor,
        shift: torch.Tensor,
        scale: torch.Tensor,
        t_idx: torch.Tensor,
    ) -> torch.Tensor:
        normed = self.norm(rows)
        return (normed * (1.0 + scale.index_select(0, t_idx)) + shift.index_select(0, t_idx)).to(torch.float32)

    def forward(
        self,
        hidden_states: torch.Tensor,
        time_embedding: torch.Tensor,
        timestep_indices: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        *,
        condition_video_rows: int = 0,
        lora_time_embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shift, scale = self.adaln_proj(
            time_embedding,
            output_dtype=hidden_states.dtype,
            lora_time_embedding=lora_time_embedding,
        )
        bsz = hidden_states.shape[0]
        total_video = int(video_indices.shape[0])

        if total_video == 0 or condition_video_rows >= total_video:
            video_out = hidden_states.new_zeros((bsz, total_video, self.video_out.out_features), dtype=torch.float32)
        elif condition_video_rows <= 0:
            v_h = self._modulate(
                hidden_states.index_select(1, video_indices),
                shift,
                scale,
                timestep_indices.index_select(0, video_indices),
            )
            video_out = self.video_out(v_h)
        else:
            active_idx = video_indices[condition_video_rows:]
            v_h = self._modulate(
                hidden_states.index_select(1, active_idx),
                shift,
                scale,
                timestep_indices.index_select(0, active_idx),
            )
            video_out = hidden_states.new_zeros((bsz, total_video, self.video_out.out_features), dtype=torch.float32)
            video_out[:, condition_video_rows:] = self.video_out(v_h)

        if audio_indices.numel() == 0:
            audio_out = hidden_states.new_zeros((bsz, 0, self.audio_out.out_features), dtype=torch.float32)
        else:
            a_h = self._modulate(
                hidden_states.index_select(1, audio_indices),
                shift,
                scale,
                timestep_indices.index_select(0, audio_indices),
            )
            audio_out = self.audio_out(a_h)

        return video_out, audio_out


class H3StepCache:
    """First-block F1B0 step cache supporting both single-GPU and split-GPU execution."""

    _THRESHOLDS = {"Exact": 0.0, "Balanced": 0.08, "Fast": 0.12}

    def __init__(self) -> None:
        self.mode: str = "Exact"
        self.total_steps: int = 0
        self.step_index: int = 0
        self.active_lora: str = "off"
        self.max_consecutive_hits: int = 2
        self.consecutive_hits: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.prev_b0_delta: torch.Tensor | None = None
        self.prev_tail_residual: torch.Tensor | None = None

    def clear(self) -> None:
        self.step_index = 0
        self.consecutive_hits = 0
        self.hits = 0
        self.misses = 0
        self.prev_b0_delta = None
        self.prev_tail_residual = None

    def configure(self, *, enabled: bool, total_steps: int, active_lora: str, cache_mode: str | None = None) -> None:
        mode = cache_mode or ("Balanced" if enabled else "Exact")
        if not enabled or total_steps <= 8 or active_lora in _TURBO_LORA_NAMES:
            mode = "Exact"
        if mode not in self._THRESHOLDS:
            mode = "Exact"
        self.mode = mode
        self.total_steps = int(total_steps)
        self.active_lora = active_lora
        self.clear()

    @property
    def active(self) -> bool:
        return self.mode != "Exact" and self.total_steps > 8 and self.active_lora not in _TURBO_LORA_NAMES

    def should_hit(self, b0_delta: torch.Tensor) -> bool:
        if not self.active:
            return False
        if self.step_index <= 0 or self.step_index >= self.total_steps - 1:
            return False
        if self.prev_b0_delta is None or self.prev_tail_residual is None:
            return False
        if self.prev_b0_delta.shape != b0_delta.shape or self.prev_b0_delta.device != b0_delta.device:
            return False
        if self.consecutive_hits >= self.max_consecutive_hits:
            return False
        denom = self.prev_b0_delta.abs().mean().clamp(min=1e-5)
        rel_diff = float(((b0_delta - self.prev_b0_delta).abs().mean() / denom).item())
        return rel_diff < self._THRESHOLDS[self.mode]

    def record_hit(self) -> None:
        self.consecutive_hits += 1
        self.hits += 1
        self.step_index += 1

    def record_miss(self, b0_delta: torch.Tensor, tail_residual: torch.Tensor) -> None:
        self.prev_b0_delta = b0_delta.detach()
        self.prev_tail_residual = tail_residual.detach()
        self.consecutive_hits = 0
        self.misses += 1
        self.step_index += 1


class H3NVFP4Transformer(nn.Module):
    """Pruned NVFP4 MiniMax-H3 DiT implementing the `MiniMaxH3Transformer3DModel.forward` contract."""

    def __init__(
        self,
        *,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        hidden_size: int = 5376,
        num_layers: int = 50,
        num_refiner_layers: int = 2,
        ffn_dim: int = 14336,
        in_channels: int = 24,
        audio_in_channels: int = 32,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 5120,
        time_embed_dim: int = 2688,
        adaln_in_dim: int = 8,
        rope_freq_dim: int = 16,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
        compute_dtype: torch.dtype = torch.bfloat16,
        attention_backend: str = "_native_cudnn",
        use_native_nvfp4: bool = False,
        devices: tuple[torch.device, ...] = (torch.device("cpu"),),
        split_block: int | None = None,
        mlp_chunk_tokens: int = 0,
        cache_dit_enabled: bool = False,
        sol_attn_enabled: bool = False,
    ) -> None:
        super().__init__()
        video_patch_dim = int(in_channels) * int(patch_size[0]) * int(patch_size[1]) * int(patch_size[2])
        rot_dim = min(int(attention_head_dim), 6 * int(rope_freq_dim))

        self.config = SimpleNamespace(
            num_attention_heads=int(num_attention_heads),
            attention_head_dim=int(attention_head_dim),
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            num_refiner_layers=int(num_refiner_layers),
            ffn_dim=int(ffn_dim),
            in_channels=int(in_channels),
            audio_in_channels=int(audio_in_channels),
            patch_size=tuple(patch_size),
            text_dim=int(text_dim),
            time_embed_dim=int(time_embed_dim),
            adaln_in_dim=int(adaln_in_dim),
            rope_freq_dim=int(rope_freq_dim),
            rope_theta=float(rope_theta),
            norm_eps=float(norm_eps),
            qk_norm_eps=float(qk_norm_eps),
            final_norm_eps=float(final_norm_eps),
        )

        self.compute_dtype = compute_dtype
        self.attention_backend = attention_backend
        self.use_native_nvfp4 = bool(use_native_nvfp4)
        self.devices = tuple(torch.device(d) for d in devices)
        self.split_block = split_block if (len(self.devices) > 1 and split_block is not None and 0 < split_block < num_layers) else None
        self.mlp_chunk_tokens = int(mlp_chunk_tokens)
        self.cache_dit_enabled = bool(cache_dit_enabled)
        self.sol_attn_enabled = bool(sol_attn_enabled)

        self.video_patch_proj = H3Linear(video_patch_dim, hidden_size, bias=True, upcast_fp32=True)
        self.audio_patch_proj = H3Linear(audio_in_channels, hidden_size, bias=True, upcast_fp32=True)
        self.condition_proj = H3Linear(text_dim, hidden_size, bias=True)
        self.register_buffer("adaln_t_table", None, persistent=True)
        self.register_buffer("silu_t_emb_grid", None, persistent=False)
        self.rope = H3RotaryPosEmbed(rope_freq_dim=rope_freq_dim, rope_theta=rope_theta)

        self.token_refiner = H3TokenRefiner(
            hidden_size,
            num_attention_heads,
            attention_head_dim,
            ffn_dim,
            num_refiner_layers,
            norm_eps,
            qk_norm_eps,
            final_norm_eps,
            attention_backend,
        )
        self.blocks = nn.ModuleList(
            [
                H3TransformerBlock(
                    hidden_size,
                    num_attention_heads,
                    attention_head_dim,
                    ffn_dim,
                    adaln_in_dim,
                    norm_eps,
                    qk_norm_eps,
                    rot_dim,
                    use_native_nvfp4=use_native_nvfp4,
                    attention_backend=attention_backend,
                    mlp_chunk_tokens=mlp_chunk_tokens,
                    sol_attn_enabled=sol_attn_enabled,
                    time_embed_dim=time_embed_dim,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_layer = H3FinalLayer(
            hidden_size,
            adaln_in_dim,
            video_patch_dim,
            audio_in_channels,
            final_norm_eps,
            time_embed_dim=time_embed_dim,
        )

        self._step_cache = H3StepCache()
        self._request_cache: dict[str, Any] = {}
        self._condition_video_rows: int = 0
        self._last_cache_hit: bool = False

    @property
    def dtype(self) -> torch.dtype:
        return self.compute_dtype

    @property
    def device(self) -> torch.device:
        return self.devices[0]

    def set_attention_backend(self, backend: str) -> None:
        """Update SDPA backend across token refiner and all transformer blocks."""
        self.attention_backend = backend
        for block in self.token_refiner.blocks:
            block.attn.attention_backend = backend
        for block in self.blocks:
            block.attn.attention_backend = backend

    def set_silu_t_emb_grid(self, grid: torch.Tensor | None) -> None:
        """Install or clear `[1025, 2688]` precomputed `silu(temb)` grid on `devices[0]`."""
        if grid is None:
            self.silu_t_emb_grid = None
        else:
            self.silu_t_emb_grid = grid.to(device=self.devices[0], dtype=self.compute_dtype)

    def begin_request(
        self,
        *,
        total_steps: int = 0,
        active_lora: str = "off",
        cache_mode: str | None = None,
    ) -> None:
        """Reset per-request caches and configure F1B0 step caching."""
        self._request_cache.clear()
        self._step_cache.configure(
            enabled=self.cache_dit_enabled,
            total_steps=total_steps,
            active_lora=active_lora,
            cache_mode=cache_mode,
        )

    def set_step_context(
        self,
        *,
        step_index: int,
        total_steps: int | None = None,
        active_lora: str | None = None,
    ) -> None:
        """Update current step index (and optional total steps / active LoRA) before `forward`."""
        if total_steps is not None or active_lora is not None:
            new_total = self._step_cache.total_steps if total_steps is None else int(total_steps)
            new_lora = self._step_cache.active_lora if active_lora is None else active_lora
            if new_total != self._step_cache.total_steps or new_lora != self._step_cache.active_lora:
                self._step_cache.configure(
                    enabled=self.cache_dit_enabled,
                    total_steps=new_total,
                    active_lora=new_lora,
                    cache_mode=self._step_cache.mode if self.cache_dit_enabled else "Exact",
                )
        self._step_cache.step_index = int(step_index)

    def clear_cache(self) -> None:
        self._request_cache.clear()
        self._step_cache.clear()

    def to_devices(self, devices: tuple[torch.device, ...], split_block: int | None = None) -> H3NVFP4Transformer:
        """Place transformer across 1 or 2 GPUs with `blocks[split_block:]` + `final_layer` on GPU 1."""
        devs = tuple(torch.device(d) for d in devices)
        num_layers = len(self.blocks)
        resolved_split = split_block if (len(devs) > 1 and split_block is not None and 0 < split_block < num_layers) else None
        dev0 = devs[0]
        dev1 = devs[1] if resolved_split is not None else dev0

        self.video_patch_proj.to(dev0)
        self.audio_patch_proj.to(dev0)
        self.condition_proj.to(dev0)
        self.token_refiner.to(dev0)
        self.rope.to(dev0)
        if self.adaln_t_table is not None:
            self.adaln_t_table = self.adaln_t_table.to(dev0)
        if self.silu_t_emb_grid is not None:
            self.silu_t_emb_grid = self.silu_t_emb_grid.to(dev0)

        boundary = num_layers if resolved_split is None else resolved_split
        for idx, block in enumerate(self.blocks):
            block.to(dev0 if idx < boundary else dev1)
        self.final_layer.to(dev1)

        self.devices = devs
        self.split_block = resolved_split
        self.clear_cache()
        return self

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> H3NVFP4Transformer:
        saved_table = self._buffers.get("adaln_t_table")
        if saved_table is not None:
            self._buffers["adaln_t_table"] = None
        super()._apply(fn)
        if saved_table is not None:
            probe_dev = fn(torch.empty((), dtype=torch.float32, device=saved_table.device)).device
            self._buffers["adaln_t_table"] = saved_table.to(device=probe_dev, dtype=torch.float32)
        return self

    def to(self, *args, **kwargs) -> H3NVFP4Transformer:
        device, dtype, *_ = torch._C._nn._parse_to(*args, **kwargs)
        result = super().to(*args, **kwargs)
        if device is not None:
            self.devices = (torch.device(device),)
            self.split_block = None
        if dtype is not None:
            self.compute_dtype = dtype
        self.clear_cache()
        return result

    @staticmethod
    def _tensor_matches(cached: torch.Tensor | None, current: torch.Tensor) -> bool:
        if cached is None or cached.shape != current.shape or cached.dtype != current.dtype:
            return False
        if cached is current:
            return True
        return bool(torch.equal(cached, current.to(cached.device)))

    def _compute_condition_video_rows(self, video_indices: torch.Tensor) -> int:
        cached_vid = self._request_cache.get("video_indices_cpu")
        if cached_vid is not None and cached_vid.shape == video_indices.shape and torch.equal(
            cached_vid, video_indices.detach().cpu()
        ):
            return int(self._request_cache["condition_video_rows"])
        host = video_indices.detach().cpu()
        if host.numel() <= 1:
            cond_rows = 0
        else:
            discontinuities = (host[1:] - host[:-1] != 1).nonzero().flatten()
            cond_rows = int(discontinuities[-1].item()) + 1 if len(discontinuities) else 0
        self._request_cache["video_indices_cpu"] = host
        self._request_cache["condition_video_rows"] = cond_rows
        return cond_rows

    def _prepare_structural(
        self,
        position_ids: torch.Tensor,
        token_tags: torch.Tensor,
        timestep_indices: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        dev0: torch.device,
        dev1: torch.device,
    ) -> dict[str, Any]:
        cache = self._request_cache
        same_pos = self._tensor_matches(cache.get("position_ids_ref"), position_ids)
        same_tags = self._tensor_matches(cache.get("token_tags_ref"), token_tags)
        same_tidx = self._tensor_matches(cache.get("timestep_indices_ref"), timestep_indices)
        same_vidx = self._tensor_matches(cache.get("video_indices_ref"), video_indices)
        same_aidx = self._tensor_matches(cache.get("audio_indices_ref"), audio_indices)

        if same_pos and same_tags and same_tidx and same_vidx and same_aidx and "dev0" in cache:
            return cache

        pos_0 = position_ids.to(device=dev0)
        tags_0 = token_tags.to(device=dev0, dtype=torch.long)
        tidx_0 = timestep_indices.to(device=dev0, dtype=torch.long)
        vidx_0 = video_indices.to(device=dev0, dtype=torch.long)
        aidx_0 = audio_indices.to(device=dev0, dtype=torch.long)

        rope_0 = self.rope(pos_0, self.compute_dtype, as_freqs_cis=self.use_native_nvfp4)
        adaln_0 = tidx_0 * MINIMAX_H3_MODALITY_NUM + tags_0.clamp(min=0)
        is_pad = tags_0 < 0
        mask_0 = (is_pad[None, :] == is_pad[:, None]) if bool(is_pad.any()) else None

        cache.clear()
        cache["position_ids_ref"] = pos_0
        cache["token_tags_ref"] = tags_0
        cache["timestep_indices_ref"] = tidx_0
        cache["video_indices_ref"] = vidx_0
        cache["audio_indices_ref"] = aidx_0
        cache["condition_video_rows"] = self._compute_condition_video_rows(vidx_0)
        cache["dev0"] = {
            "rope": rope_0,
            "adaln": adaln_0,
            "mask": mask_0,
            "tidx": tidx_0,
            "vidx": vidx_0,
            "aidx": aidx_0,
        }

        if dev1 != dev0:
            rope_1 = (
                rope_0.to(dev1)
                if isinstance(rope_0, torch.Tensor)
                else (rope_0[0].to(dev1), rope_0[1].to(dev1))
            )
            cache["dev1"] = {
                "rope": rope_1,
                "adaln": adaln_0.to(dev1),
                "mask": mask_0.to(dev1) if mask_0 is not None else None,
                "tidx": tidx_0.to(dev1),
                "vidx": vidx_0.to(dev1),
                "aidx": aidx_0.to(dev1),
            }
        else:
            cache["dev1"] = cache["dev0"]
        return cache

    def _interpolate_timestep(self, timestep: torch.Tensor, dev0: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
        table = self.adaln_t_table
        if table is None:
            raise RuntimeError("H3NVFP4Transformer has no adaln_t_table loaded")
        t_f32 = timestep.to(device=dev0, dtype=torch.float32)
        pos = t_f32.clamp(0.0, 1.0) * (table.shape[0] - 1)
        lower = pos.floor().long().clamp(max=table.shape[0] - 2)
        frac = (pos - lower).to(table.dtype).unsqueeze(1)
        t_emb = torch.lerp(table.index_select(0, lower), table.index_select(0, lower + 1), frac)

        lora_t_emb = None
        if self.silu_t_emb_grid is not None:
            egrid = self.silu_t_emb_grid
            lora_t_emb = torch.lerp(
                egrid.index_select(0, lower).float(),
                egrid.index_select(0, lower + 1).float(),
                frac.float(),
            ).to(dtype=self.compute_dtype)
        return t_emb, lora_t_emb

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor]:
        del attention_kwargs  # LoRA scaling is already baked into branch weights.
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(f"`position_ids` must be `(seq_len, 3)`, got {tuple(position_ids.shape)}")
        sequence_length = int(position_ids.shape[0])
        if token_tags.shape != (sequence_length,) or timestep_indices.shape != (sequence_length,):
            raise ValueError(
                "`token_tags` and `timestep_indices` must match `position_ids` length "
                f"{sequence_length}, got {tuple(token_tags.shape)} and {tuple(timestep_indices.shape)}"
            )

        dev0 = self.devices[0]
        dev1 = self.devices[1] if (len(self.devices) > 1 and self.split_block is not None) else dev0
        struct = self._prepare_structural(
            position_ids, token_tags, timestep_indices, video_indices, audio_indices, dev0, dev1
        )
        self._condition_video_rows = int(struct["condition_video_rows"])
        d0, d1 = struct["dev0"], struct["dev1"]

        tidx_dev0_text = text_indices.to(device=dev0, dtype=torch.long)
        video_embeds = self.video_patch_proj(hidden_states.to(device=dev0))
        audio_embeds = self.audio_patch_proj(audio_hidden_states.to(device=dev0))
        if tidx_dev0_text.numel() > 0:
            text_embeds = self.condition_proj(encoder_hidden_states.to(device=dev0, dtype=self.compute_dtype))
            text_embeds = self.token_refiner(text_embeds)
            bsz = text_embeds.shape[0]
        else:
            text_embeds = None
            bsz = video_embeds.shape[0]

        packed = torch.zeros(
            (bsz, sequence_length, self.config.hidden_size),
            device=dev0,
            dtype=self.compute_dtype,
        )
        grad = torch.is_grad_enabled()
        if text_embeds is not None:
            packed = packed.index_copy(1, tidx_dev0_text, text_embeds.to(self.compute_dtype)) if grad else packed.index_copy_(1, tidx_dev0_text, text_embeds.to(self.compute_dtype))
        if d0["vidx"].numel() > 0:
            v_cast = video_embeds.to(self.compute_dtype)
            packed = packed.index_copy(1, d0["vidx"], v_cast) if grad else packed.index_copy_(1, d0["vidx"], v_cast)
        if d0["aidx"].numel() > 0:
            a_cast = audio_embeds.to(self.compute_dtype)
            packed = packed.index_copy(1, d0["aidx"], a_cast) if grad else packed.index_copy_(1, d0["aidx"], a_cast)

        t_emb_0, lora_t_emb_0 = self._interpolate_timestep(timestep, dev0)
        t_emb_1 = t_emb_0.to(dev1) if dev1 != dev0 else t_emb_0
        lora_t_emb_1 = (lora_t_emb_0.to(dev1) if dev1 != dev0 else lora_t_emb_0) if lora_t_emb_0 is not None else None

        split = len(self.blocks) if self.split_block is None else self.split_block
        step_idx = self._step_cache.step_index

        if self._step_cache.active and len(self.blocks) > 0:
            after_b0 = self.blocks[0](
                packed,
                t_emb_0,
                d0["adaln"],
                d0["rope"],
                d0["mask"],
                lora_time_embedding=lora_t_emb_0,
                step_index=step_idx,
            )
            b0_delta = after_b0 - packed
            if self._step_cache.should_hit(b0_delta):
                after_b0_dev1 = after_b0.to(dev1) if dev1 != dev0 else after_b0
                packed_out = after_b0_dev1 + self._step_cache.prev_tail_residual
                self._step_cache.record_hit()
                self._last_cache_hit = True
            else:
                cur = after_b0
                for idx in range(1, split):
                    cur = self.blocks[idx](
                        cur,
                        t_emb_0,
                        d0["adaln"],
                        d0["rope"],
                        d0["mask"],
                        lora_time_embedding=lora_t_emb_0,
                        step_index=step_idx,
                    )
                if dev1 != dev0:
                    cur = cur.to(dev1)
                for idx in range(split, len(self.blocks)):
                    cur = self.blocks[idx](
                        cur,
                        t_emb_1,
                        d1["adaln"],
                        d1["rope"],
                        d1["mask"],
                        lora_time_embedding=lora_t_emb_1,
                        step_index=step_idx,
                    )
                after_b0_dev1 = after_b0.to(dev1) if dev1 != dev0 else after_b0
                self._step_cache.record_miss(b0_delta, cur - after_b0_dev1)
                self._last_cache_hit = False
                packed_out = cur
        else:
            cur = packed
            for idx in range(split):
                cur = self.blocks[idx](
                    cur,
                    t_emb_0,
                    d0["adaln"],
                    d0["rope"],
                    d0["mask"],
                    lora_time_embedding=lora_t_emb_0,
                    step_index=step_idx,
                )
            if dev1 != dev0:
                cur = cur.to(dev1)
            for idx in range(split, len(self.blocks)):
                cur = self.blocks[idx](
                    cur,
                    t_emb_1,
                    d1["adaln"],
                    d1["rope"],
                    d1["mask"],
                    lora_time_embedding=lora_t_emb_1,
                    step_index=step_idx,
                )
            self._step_cache.step_index += 1
            self._last_cache_hit = False
            packed_out = cur

        video_out, audio_out = self.final_layer(
            packed_out,
            t_emb_1,
            d1["tidx"],
            d1["vidx"],
            d1["aidx"],
            condition_video_rows=self._condition_video_rows,
            lora_time_embedding=lora_t_emb_1,
        )
        if not return_dict:
            return (video_out, audio_out)
        return MiniMaxH3TransformerOutput(sample=video_out, audio_sample=audio_out)


def _infer_checkpoint_spec(handle: Any, keys: set[str]) -> dict[str, Any]:
    block_ids = sorted(
        {int(k.split(".", 2)[1]) for k in keys if k.startswith("blocks.") and k.endswith(".norm1.weight")}
    )
    ref_ids = sorted(
        {int(k.split(".", 3)[2]) for k in keys if k.startswith("token_refiner.blocks.") and k.endswith(".norm1.weight")}
    )
    cond_shape = handle.get_slice("condition_proj.weight").get_shape()
    vid_shape = handle.get_slice("video_patch_proj.weight").get_shape()
    aud_shape = handle.get_slice("audio_patch_proj.weight").get_shape()
    head_dim = int(handle.get_slice("blocks.0.attn.q_norm.weight").get_shape()[0])

    # Packed 4-bit NVFP4 stores two nibbles per byte and always carries `weight_scale_2`;
    # 8-bit FP8 (`weight_scale` only) and dense BF16 store logical width directly.
    out_proj_shape = handle.get_slice("blocks.0.attn.out_proj.weight").get_shape()
    inner_dim = int(out_proj_shape[1]) * (2 if "blocks.0.attn.out_proj.weight_scale_2" in keys else 1)
    fc2_shape = handle.get_slice("blocks.0.mlp.fc2.weight").get_shape()
    ffn_dim = int(fc2_shape[1]) * (2 if "blocks.0.mlp.fc2.weight_scale_2" in keys else 1)

    rope_freq_dim = int(handle.get_slice("rope.inv_freq").get_shape()[0]) if "rope.inv_freq" in keys else 16
    adaln_in_dim = int(handle.get_slice("adaln_t_table").get_shape()[1]) if "adaln_t_table" in keys else 8
    return {
        "num_layers": len(block_ids),
        "num_refiner_layers": len(ref_ids),
        "hidden_size": int(cond_shape[0]),
        "text_dim": int(cond_shape[1]),
        "in_channels": int(vid_shape[1]) // 4,
        "audio_in_channels": int(aud_shape[1]),
        "attention_head_dim": head_dim,
        "num_attention_heads": inner_dim // head_dim,
        "ffn_dim": ffn_dim,
        "rope_freq_dim": rope_freq_dim,
        "adaln_in_dim": adaln_in_dim,
    }


def load_nvfp4_transformer(
    safetensors_path_or_repo: str,
    profile: HardwareProfile,
    filename: str = "minimax_h3_fl2va_pruned_nvfp4.safetensors",
    **overrides: Any,
) -> H3NVFP4Transformer:
    """Stream pruned NVFP4 DiT weights from `safe_open` directly onto `profile.devices`."""
    from safetensors import safe_open

    ckpt_path = resolve_nvfp4_file(safetensors_path_or_repo, filename)
    with safe_open(ckpt_path, framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        spec = _infer_checkpoint_spec(handle, keys)

        compute_dtype = overrides.get("compute_dtype", profile.compute_dtype)
        attention_backend = overrides.get("attention_backend", profile.attention_backend)
        use_native_nvfp4 = bool(overrides.get("use_native_nvfp4", profile.use_native_nvfp4))
        mlp_chunk_tokens = int(overrides.get("mlp_chunk_tokens", profile.mlp_chunk_tokens))
        cache_dit_enabled = bool(overrides.get("cache_dit_enabled", profile.cache_dit_enabled))
        sol_attn_enabled = bool(overrides.get("sol_attn_enabled", _env_flag("H3_SOL_ATTN")))

        devices = tuple(torch.device(d) for d in overrides.get("devices", profile.devices))
        raw_split = overrides.get("dit_split_block", profile.dit_split_block)
        num_layers = spec["num_layers"]
        if len(devices) > 1 and raw_split is not None and num_layers > 1:
            split_block: int | None = min(int(raw_split), num_layers // 2 if int(raw_split) >= num_layers else int(raw_split))
        else:
            split_block = None

        model = H3NVFP4Transformer(
            num_attention_heads=spec["num_attention_heads"],
            attention_head_dim=spec["attention_head_dim"],
            hidden_size=spec["hidden_size"],
            num_layers=num_layers,
            num_refiner_layers=spec["num_refiner_layers"],
            ffn_dim=spec["ffn_dim"],
            in_channels=spec["in_channels"],
            audio_in_channels=spec["audio_in_channels"],
            text_dim=spec["text_dim"],
            adaln_in_dim=spec["adaln_in_dim"],
            rope_freq_dim=spec["rope_freq_dim"],
            compute_dtype=compute_dtype,
            attention_backend=attention_backend,
            use_native_nvfp4=use_native_nvfp4,
            devices=devices,
            split_block=split_block,
            mlp_chunk_tokens=mlp_chunk_tokens,
            cache_dit_enabled=cache_dit_enabled,
            sol_attn_enabled=sol_attn_enabled,
        )

        dev0 = devices[0]
        dev1 = devices[1] if split_block is not None else dev0

        model.video_patch_proj.load_from_safe_open(handle, "video_patch_proj", dev0, compute_dtype, upcast_fp32=True, available_keys=keys)
        model.audio_patch_proj.load_from_safe_open(handle, "audio_patch_proj", dev0, compute_dtype, upcast_fp32=True, available_keys=keys)
        model.condition_proj.load_from_safe_open(handle, "condition_proj", dev0, compute_dtype, available_keys=keys)
        model.adaln_t_table = handle.get_tensor("adaln_t_table").to(device=dev0, dtype=torch.float32)
        if "rope.inv_freq" in keys:
            model.rope.load_from_safe_open(handle, "rope.inv_freq", dev0)
        else:
            model.rope.to(dev0)

        for idx, ref_block in enumerate(model.token_refiner.blocks):
            pfx = f"token_refiner.blocks.{idx}"
            ref_block.norm1.load_from_safe_open(handle, f"{pfx}.norm1.weight", dev0, compute_dtype)
            ref_block.attn.qkv_proj.load_from_safe_open(handle, f"{pfx}.attn.qkv_proj", dev0, compute_dtype, use_native_nvfp4=False, available_keys=keys)
            ref_block.attn.q_norm.load_from_safe_open(handle, f"{pfx}.attn.q_norm.weight", dev0, compute_dtype)
            ref_block.attn.k_norm.load_from_safe_open(handle, f"{pfx}.attn.k_norm.weight", dev0, compute_dtype)
            ref_block.attn.out_proj.load_from_safe_open(handle, f"{pfx}.attn.out_proj", dev0, compute_dtype, use_native_nvfp4=False, available_keys=keys)
            ref_block.norm2.load_from_safe_open(handle, f"{pfx}.norm2.weight", dev0, compute_dtype)
            ref_block.mlp.fc1.load_from_safe_open(handle, f"{pfx}.mlp.fc1", dev0, compute_dtype, use_native_nvfp4=False, available_keys=keys)
            ref_block.mlp.fc2.load_from_safe_open(handle, f"{pfx}.mlp.fc2", dev0, compute_dtype, use_native_nvfp4=False, available_keys=keys)
        model.token_refiner.final_norm.load_from_safe_open(handle, "token_refiner.final_norm.weight", dev0, compute_dtype)

        boundary = num_layers if split_block is None else split_block
        for idx, block in enumerate(model.blocks):
            target_dev = dev0 if idx < boundary else dev1
            pfx = f"blocks.{idx}"
            block.norm1.load_from_safe_open(handle, f"{pfx}.norm1.weight", target_dev, compute_dtype)
            block.attn.qkv_proj.load_from_safe_open(handle, f"{pfx}.attn.qkv_proj", target_dev, compute_dtype, use_native_nvfp4=use_native_nvfp4, available_keys=keys)
            block.attn.q_norm.load_from_safe_open(handle, f"{pfx}.attn.q_norm.weight", target_dev, compute_dtype)
            block.attn.k_norm.load_from_safe_open(handle, f"{pfx}.attn.k_norm.weight", target_dev, compute_dtype)
            block.attn.out_proj.load_from_safe_open(handle, f"{pfx}.attn.out_proj", target_dev, compute_dtype, use_native_nvfp4=use_native_nvfp4, available_keys=keys)
            block.norm2.load_from_safe_open(handle, f"{pfx}.norm2.weight", target_dev, compute_dtype)
            block.mlp.fc1.load_from_safe_open(handle, f"{pfx}.mlp.fc1", target_dev, compute_dtype, use_native_nvfp4=use_native_nvfp4, available_keys=keys)
            block.mlp.fc2.load_from_safe_open(handle, f"{pfx}.mlp.fc2", target_dev, compute_dtype, use_native_nvfp4=use_native_nvfp4, available_keys=keys)
            block.adaln_proj.load_from_safe_open(handle, f"{pfx}.adaln_proj", target_dev, available_keys=keys)

        model.final_layer.norm.load_from_safe_open(handle, "final_layer.norm.weight", dev1, compute_dtype)
        model.final_layer.adaln_proj.load_from_safe_open(handle, "final_layer.adaln_proj", dev1, available_keys=keys)
        model.final_layer.video_out.load_from_safe_open(handle, "final_layer.video_out", dev1, compute_dtype, upcast_fp32=True, available_keys=keys)
        model.final_layer.audio_out.load_from_safe_open(handle, "final_layer.audio_out", dev1, compute_dtype, upcast_fp32=True, available_keys=keys)

    model.requires_grad_(False)
    model.eval()
    return model
