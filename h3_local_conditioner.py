"""Local 4-bit Qwen3-VL-32B layer-50 AWQ+NVFP4 conditioner with Layer-25 multi-GPU split."""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
import os

import torch
import torch.nn as nn

from h3_nvfp4_ops import H3Linear
from h3_runtime import (
    DEFAULT_CONFIG_REPO,
    HardwareProfile,
    detect_hardware_profile,
    empty_weights_context as _empty_weights_context,
    resolve_nvfp4_file,
)

DEFAULT_QWEN_LAYERS = 50
DEFAULT_QWEN_SPLIT_LAYER = 25


class QuantizedEmbedding(nn.Module):
    """INT8 tensor-wise quantized vocabulary embedding (`weight [V, D]` + `weight_scale [V, 1]`)."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        padding_idx: int | None = None,
        compute_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = padding_idx
        self.compute_dtype = compute_dtype
        self.register_buffer("weight", None, persistent=True)
        self.register_buffer("weight_scale", None, persistent=True)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> QuantizedEmbedding:
        probe_dev = self.weight.device if self.weight is not None else torch.device("cpu")
        target_dev = fn(torch.empty((), dtype=torch.float32, device=probe_dev)).device
        if self.weight is not None:
            self.weight = self.weight.to(device=target_dev)
        if self.weight_scale is not None:
            self.weight_scale = self.weight_scale.to(device=target_dev, dtype=torch.float32)
        return self

    def load_from_safe_open(
        self,
        handle: Any,
        prefix: str,
        device: torch.device | str,
        compute_dtype: torch.dtype,
        *,
        available_keys: set[str] | frozenset[str] | None = None,
    ) -> None:
        keys = set(handle.keys()) if available_keys is None else available_keys
        dev = torch.device(device)
        self.compute_dtype = compute_dtype
        w = handle.get_tensor(f"{prefix}.weight")
        self.num_embeddings = int(w.shape[0])
        self.embedding_dim = int(w.shape[1])

        scale_key = f"{prefix}.weight_scale"
        if scale_key in keys:
            self.weight = w.to(device=dev)
            self.weight_scale = handle.get_tensor(scale_key).to(device=dev, dtype=torch.float32)
        else:
            self.weight = w.to(device=dev, dtype=compute_dtype)
            self.weight_scale = None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.weight is None:
            raise RuntimeError("QuantizedEmbedding has no weights loaded")
        flat = input_ids.reshape(-1)
        if flat.device != self.weight.device:
            flat = flat.to(self.weight.device)
        rows = self.weight.index_select(0, flat).reshape(*input_ids.shape, self.embedding_dim)
        out = rows.to(dtype=self.compute_dtype)
        if self.weight_scale is not None:
            scales = self.weight_scale.index_select(0, flat).reshape(*input_ids.shape, 1).to(dtype=self.compute_dtype)
            out = out * scales if torch.is_grad_enabled() else out.mul_(scales)
        return out


def _move_tree_cached(value: Any, target_device: torch.device, cache: dict[int, torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        if value.device == target_device:
            return value
        key = id(value)
        cached = cache.get(key)
        if cached is None:
            cached = value.to(device=target_device)
            cache[key] = cached
        return cached
    if isinstance(value, tuple):
        return tuple(_move_tree_cached(item, target_device, cache) for item in value)
    if isinstance(value, list):
        return [_move_tree_cached(item, target_device, cache) for item in value]
    if isinstance(value, dict):
        return {k: _move_tree_cached(v, target_device, cache) for k, v in value.items()}
    return value


class Layer50Backbone(nn.Module):
    """Wraps truncated `Qwen3VLModel` so `hidden_states[num_layers]` yields unnormalized layer output."""

    def __init__(
        self,
        core: nn.Module,
        num_layers: int = DEFAULT_QWEN_LAYERS,
        devices: tuple[torch.device, ...] = (torch.device("cpu"),),
    ) -> None:
        super().__init__()
        self.core = core
        self.num_layers = int(num_layers)
        self.devices = tuple(torch.device(d) for d in devices)
        self._xfer_cache: dict[int, torch.Tensor] = {}

    def forward(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
        kwargs.pop("output_hidden_states", None)
        kwargs["use_cache"] = False
        self._xfer_cache.clear()
        try:
            outputs = self.core(*args, **kwargs)
            last_hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
            if last_hidden.device != self.devices[0]:
                last_hidden = last_hidden.to(self.devices[0])
            return SimpleNamespace(hidden_states=(None,) * self.num_layers + (last_hidden,))
        finally:
            self._xfer_cache.clear()


class LocalH3Conditioner(nn.Module):
    """Diffusers-compatible truncated Qwen3-VL conditioner with Layer-25 multi-GPU split."""

    def __init__(
        self,
        core: nn.Module,
        source_config: Any,
        *,
        num_layers: int = DEFAULT_QWEN_LAYERS,
        compute_dtype: torch.dtype = torch.float16,
        devices: tuple[torch.device, ...] = (torch.device("cpu"),),
        split_layer: int | None = None,
        tokenizer: Any = None,
        processor: Any = None,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.compute_dtype = compute_dtype
        self.devices = tuple(torch.device(d) for d in devices)
        self.split_layer = (
            int(split_layer)
            if (len(self.devices) > 1 and split_layer is not None and 0 < int(split_layer) < self.num_layers)
            else None
        )
        self.tokenizer = tokenizer
        self.processor = processor

        public_config = copy.deepcopy(source_config)
        public_config.text_config.num_hidden_layers = self.num_layers + 1
        self.config = public_config
        self.model = Layer50Backbone(core, num_layers=self.num_layers, devices=self.devices)
        self._split_hooks: list[Any] = []

        if self.split_layer is not None:
            self._install_split_hooks(self.devices[1], self.split_layer)

    @property
    def dtype(self) -> torch.dtype:
        return self.compute_dtype

    @property
    def device(self) -> torch.device:
        return self.devices[0]

    def _clear_split_hooks(self) -> None:
        for handle in self._split_hooks:
            handle.remove()
        self._split_hooks.clear()

    def _install_split_hooks(self, dev1: torch.device, split_layer: int) -> None:
        self._clear_split_hooks()
        layers = self.model.core.language_model.layers
        xfer_cache = self.model._xfer_cache

        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
            new_args = tuple(
                a.to(device=dev1) if isinstance(a, torch.Tensor) and a.device != dev1 else a
                for a in args
            )
            new_kwargs = dict(kwargs)
            if "hidden_states" in new_kwargs and isinstance(new_kwargs["hidden_states"], torch.Tensor):
                hs = new_kwargs["hidden_states"]
                if hs.device != dev1:
                    new_kwargs["hidden_states"] = hs.to(device=dev1)
            for key in ("position_embeddings", "attention_mask", "position_ids"):
                if key in new_kwargs and new_kwargs[key] is not None:
                    new_kwargs[key] = _move_tree_cached(new_kwargs[key], dev1, xfer_cache)
            return new_args, new_kwargs

        for idx in range(split_layer, len(layers)):
            self._split_hooks.append(layers[idx].register_forward_pre_hook(_pre_hook, with_kwargs=True))

    def to_devices(
        self,
        devices: tuple[torch.device, ...],
        split_block: int | None = DEFAULT_QWEN_SPLIT_LAYER,
    ) -> LocalH3Conditioner:
        """Place vision + embed + layers `0..split-1` on `devices[0]` and tail layers on `devices[1]`."""
        devs = tuple(torch.device(d) for d in devices)
        self._clear_split_hooks()
        resolved_split = (
            int(split_block)
            if (len(devs) > 1 and split_block is not None and 0 < int(split_block) < self.num_layers)
            else None
        )
        dev0 = devs[0]
        dev1 = devs[1] if resolved_split is not None else dev0

        core = self.model.core
        core.visual.to(dev0)
        core.language_model.embed_tokens.to(dev0)
        core.language_model.rotary_emb.to(dev0)
        core.language_model.norm.to(dev0)

        boundary = self.num_layers if resolved_split is None else resolved_split
        for idx, layer in enumerate(core.language_model.layers):
            layer.to(dev0 if idx < boundary else dev1)

        self.devices = devs
        self.model.devices = devs
        self.split_layer = resolved_split
        if resolved_split is not None:
            self._install_split_hooks(dev1, resolved_split)
        return self

    def to(self, *args: Any, **kwargs: Any) -> LocalH3Conditioner:
        device, dtype, *_ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None:
            self._clear_split_hooks()
        result = super().to(*args, **kwargs)
        if device is not None:
            devs = (torch.device(device),)
            self.devices = devs
            self.model.devices = devs
            self.split_layer = None
        if dtype is not None:
            self.compute_dtype = dtype
            embed = self.model.core.language_model.embed_tokens
            if hasattr(embed, "compute_dtype"):
                embed.compute_dtype = dtype
        return result

    def forward(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
        return self.model(*args, **kwargs)

    @torch.no_grad()
    def encode_prompt(
        self,
        prompt: str | list[int],
        processor: Any = None,
        tokenizer: Any = None,
        *,
        keyframes: list[Any] | None = None,
        vision_inputs: dict[str, torch.Tensor] | None = None,
        text_encoder_layer: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """Encode either a raw prompt string (+ optional keyframes) or pre-tokenized `token_ids`."""
        proc = self.processor if processor is None else processor
        tok = self.tokenizer if tokenizer is None else tokenizer
        target_dev = self.devices[0] if device is None else torch.device(device)
        target_dtype = self.compute_dtype if dtype is None else dtype
        layer_idx = self.num_layers if text_encoder_layer is None else int(text_encoder_layer)

        if isinstance(prompt, str):
            if proc is None or tok is None:
                raise RuntimeError("`processor` and `tokenizer` are required when encoding a text prompt")
            vis_inputs: dict[str, torch.Tensor] = {}
            token_ids: list[int] = []
            token_tags: list[int] = []
            if keyframes:
                vision = proc.image_processor(images=keyframes, return_tensors="pt")
                image_grid_thw = vision["image_grid_thw"]
                vis_inputs = {"pixel_values": vision["pixel_values"], "image_grid_thw": image_grid_thw}
                merge_size = proc.image_processor.merge_size**2
                for index in range(len(keyframes)):
                    num_img_toks = int(image_grid_thw[index].prod()) // merge_size
                    label_ids = tok(f"<Picture {index + 1}>: ", add_special_tokens=False)["input_ids"]
                    vis_ids = (
                        [tok.convert_tokens_to_ids("<|vision_start|>")]
                        + [tok.convert_tokens_to_ids("<|image_pad|>")] * num_img_toks
                        + [tok.convert_tokens_to_ids("<|vision_end|>")]
                    )
                    token_ids.extend(label_ids + vis_ids)
                    token_tags.extend([1] * len(label_ids) + [0] * len(vis_ids))
            prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            token_ids.extend(prompt_ids)
            token_tags.extend([1] * len(prompt_ids))
            embeds = self._forward_tokenized(token_ids, proc, vis_inputs, layer_idx, target_dev, target_dtype)
            return embeds, torch.tensor(token_tags, dtype=torch.long)

        if proc is None:
            raise RuntimeError("`processor` is required when encoding pre-tokenized prompt ids")
        return self._forward_tokenized(prompt, proc, vision_inputs or {}, layer_idx, target_dev, target_dtype)

    def _forward_tokenized(
        self,
        token_ids: list[int],
        processor: Any,
        vision_inputs: dict[str, torch.Tensor],
        layer_idx: int,
        target_dev: torch.device,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.devices[0])
        mm_types = torch.tensor(processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=self.devices[0])
        vis_kwargs = {
            name: val.to(self.devices[0], self.compute_dtype) if name.startswith("pixel_") else val.to(self.devices[0])
            for name, val in vision_inputs.items()
        }
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            mm_token_type_ids=mm_types,
            use_cache=False,
            output_hidden_states=True,
            **vis_kwargs,
        )
        return outputs.hidden_states[layer_idx].to(device=target_dev, dtype=target_dtype)


def _resolve_hf_subfolder(config_dir: str | os.PathLike[str] | None) -> tuple[str, str | None]:
    if config_dir is not None:
        base = Path(config_dir)
        for sub in (base / "text_encoder", base / "processor", base):
            if (sub / "config.json").is_file() or (sub / "tokenizer.json").is_file():
                return str(sub), None
    return DEFAULT_CONFIG_REPO, "text_encoder"


def _materialize_qwen_rotaries(core: nn.Module, config: Any, dev0: torch.device) -> None:
    v_rot = getattr(core.visual, "rotary_pos_emb", None)
    if v_rot is not None and hasattr(v_rot, "inv_freq"):
        if v_rot.inv_freq.device.type == "meta":
            dim = int(v_rot.dim)
            theta = float(getattr(v_rot, "theta", 10000.0))
            inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=dev0) / dim))
            v_rot.register_buffer("inv_freq", inv_freq, persistent=False)
        else:
            v_rot.to(dev0)

    t_rot = getattr(core.language_model, "rotary_emb", None)
    if t_rot is not None:
        has_meta = any(buf.device.type == "meta" for buf in t_rot.buffers())
        if has_meta:
            fresh = type(t_rot)(config.text_config, device=dev0)
            for name, buf in fresh.named_buffers():
                t_rot.register_buffer(name, buf.to(device=dev0, dtype=torch.float32), persistent=False)
        else:
            t_rot.to(dev0)


def load_local_conditioner(
    repo_id: str,
    filename: str = "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    config_dir: str | os.PathLike[str] | None = None,
    profile: HardwareProfile | None = None,
    *,
    safetensors_path: str | None = None,
    config_override: Any = None,
    processor_override: Any = None,
) -> tuple[LocalH3Conditioner, Any, Any]:
    """Load truncated layer-50 Qwen3-VL NVFP4-AWQ conditioner, tokenizer, and processor."""
    from safetensors import safe_open
    from transformers import Qwen3VLConfig, Qwen3VLProcessor
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    prof = detect_hardware_profile() if profile is None else profile
    compute_dtype = prof.compute_dtype
    devices = prof.devices
    dev0 = devices[0]

    ckpt_path = str(safetensors_path) if safetensors_path is not None else resolve_nvfp4_file(repo_id, filename)
    cfg_path, cfg_subfolder = _resolve_hf_subfolder(config_dir)
    if config_override is not None:
        config = copy.deepcopy(config_override)
    else:
        kwargs = {"subfolder": cfg_subfolder} if cfg_subfolder is not None else {}
        config = Qwen3VLConfig.from_pretrained(cfg_path, **kwargs)

    if processor_override is not None:
        processor = processor_override
    else:
        proc_kwargs = {"subfolder": cfg_subfolder} if cfg_subfolder is not None else {}
        processor = Qwen3VLProcessor.from_pretrained(cfg_path, **proc_kwargs)
    tokenizer = getattr(processor, "tokenizer", processor)

    with safe_open(ckpt_path, framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        layer_ids = sorted(
            {int(k.split(".", 3)[2]) for k in keys if k.startswith("model.layers.") and k.endswith(".input_layernorm.weight")}
        )
        num_layers = len(layer_ids) if layer_ids else DEFAULT_QWEN_LAYERS

        config.text_config.num_hidden_layers = num_layers
        config.text_config.use_cache = False
        config.text_config._attn_implementation = "sdpa"
        config.vision_config._attn_implementation = "sdpa"

        raw_split = prof.qwen_split_layer
        resolved_split = (
            int(raw_split)
            if (len(devices) > 1 and raw_split is not None and 0 < int(raw_split) < num_layers)
            else None
        )
        dev1 = devices[1] if resolved_split is not None else dev0

        with _empty_weights_context():
            core = Qwen3VLModel(config)

        # Load vision tower onto dev0 in compute_dtype.
        visual_state = {
            k.removeprefix("visual."): handle.get_tensor(k).to(device=dev0, dtype=compute_dtype)
            for k in keys
            if k.startswith("visual.")
        }
        core.visual.load_state_dict(visual_state, strict=True, assign=True)
        del visual_state

        # Replace embedding with compact INT8 QuantizedEmbedding on dev0.
        q_embed = QuantizedEmbedding(
            config.text_config.vocab_size,
            config.text_config.hidden_size,
            padding_idx=getattr(config.text_config, "pad_token_id", None),
            compute_dtype=compute_dtype,
        )
        q_embed.load_from_safe_open(handle, "model.embed_tokens", dev0, compute_dtype, available_keys=keys)
        core.language_model.embed_tokens = q_embed

        # Stream decoder layers 0..num_layers-1 directly onto dev0 / dev1.
        hidden_size = int(config.text_config.hidden_size)
        inter_size = int(config.text_config.intermediate_size)
        q_dim = int(config.text_config.num_attention_heads) * int(config.text_config.head_dim)
        kv_dim = int(config.text_config.num_key_value_heads) * int(config.text_config.head_dim)

        for idx in range(num_layers):
            layer_dev = dev0 if (resolved_split is None or idx < resolved_split) else dev1
            layer = core.language_model.layers[idx]
            pfx = f"model.layers.{idx}"

            for norm_mod, key in (
                (layer.input_layernorm, f"{pfx}.input_layernorm.weight"),
                (layer.post_attention_layernorm, f"{pfx}.post_attention_layernorm.weight"),
                (layer.self_attn.q_norm, f"{pfx}.self_attn.q_norm.weight"),
                (layer.self_attn.k_norm, f"{pfx}.self_attn.k_norm.weight"),
            ):
                norm_mod.weight = nn.Parameter(
                    handle.get_tensor(key).to(device=layer_dev, dtype=compute_dtype),
                    requires_grad=False,
                )

            attn_specs = (
                ("q_proj", hidden_size, q_dim),
                ("k_proj", hidden_size, kv_dim),
                ("v_proj", hidden_size, kv_dim),
                ("o_proj", q_dim, hidden_size),
            )
            for attr, in_f, out_f in attn_specs:
                lin = H3Linear(in_f, out_f, bias=False, use_native_nvfp4=prof.use_native_nvfp4)
                lin.load_from_safe_open(
                    handle,
                    f"{pfx}.self_attn.{attr}",
                    layer_dev,
                    compute_dtype,
                    use_native_nvfp4=prof.use_native_nvfp4,
                    available_keys=keys,
                )
                setattr(layer.self_attn, attr, lin)

            mlp_specs = (
                ("gate_proj", hidden_size, inter_size),
                ("up_proj", hidden_size, inter_size),
                ("down_proj", inter_size, hidden_size),
            )
            for attr, in_f, out_f in mlp_specs:
                lin = H3Linear(in_f, out_f, bias=False, use_native_nvfp4=prof.use_native_nvfp4)
                lin.load_from_safe_open(
                    handle,
                    f"{pfx}.mlp.{attr}",
                    layer_dev,
                    compute_dtype,
                    use_native_nvfp4=prof.use_native_nvfp4,
                    available_keys=keys,
                )
                setattr(layer.mlp, attr, lin)

        # MiniMax-H3 reads the unnormalized output after layer 49.
        core.language_model.norm = nn.Identity()
        _materialize_qwen_rotaries(core, config, dev0)

    conditioner = LocalH3Conditioner(
        core,
        config,
        num_layers=num_layers,
        compute_dtype=compute_dtype,
        devices=devices,
        split_layer=resolved_split,
        tokenizer=tokenizer,
        processor=processor,
    ).requires_grad_(False).eval()
    return conditioner, tokenizer, processor
