"""Qwen3.5-VL integration for STC-Cacher and STC-Pruner.

This adapter is intentionally feature-extraction scoped.  The multi-turn
Qwen3.5 ReKV runner encodes sampled frames into visual embeddings, then streams
those embeddings into the language-model KV cache.  In that path there are no
Qwen multimodal placeholder tokens to keep in sync, so STC-Pruner can reduce
the returned per-frame visual embeddings directly.

Do not use this patch for a generic ``model.forward(pixel_values=...)`` call
unless the prompt-side visual placeholder count is also reduced accordingly.
"""

from __future__ import annotations

import types
import importlib.util
from typing import Any, Optional

import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPooling

from stc.cacher.state import STCCache, default_cache
from stc.config import CacheConfig, ModelConfig, default_config
from stc.core.selectors import select_dynamic_token_indices
from stc.pruner import STCPruner

try:  # Qwen3.5 dispatches vision attention through these helpers at runtime.
    from transformers.models.qwen3_5 import modeling_qwen3_5 as _qwen35_mod
except Exception:  # noqa: BLE001 - keep the integration importable in non-Qwen envs.
    _qwen35_mod = None


_REFERENCE_ATTRS = (
    "reference_frame_key",
    "reference_frame_value",
    "reference_frame_attn_out",
    "reference_frame_mlp_out",
)


def _layer_cache(layer: nn.Module) -> STCCache:
    cache = getattr(layer, "_stc_cache", None)
    return cache if cache is not None else default_cache()


def _layer_cache_config(layer: nn.Module) -> CacheConfig:
    config = getattr(layer, "_stc_config", None)
    return config if config is not None else default_config().cache


def _has_reference(layer: nn.Module) -> bool:
    return all(hasattr(layer, name) for name in _REFERENCE_ATTRS)


def _store_reference(layer: nn.Module, name: str, tensor: torch.Tensor) -> None:
    src = tensor.detach()
    buf = getattr(layer, name, None)
    if (
        buf is None
        or tuple(buf.shape) != tuple(src.shape)
        or buf.dtype != src.dtype
        or buf.device != src.device
    ):
        buf = torch.empty_like(src)
        setattr(layer, name, buf)
    buf.copy_(src)


def _filled_buffer(layer: nn.Module, name: str, reference: torch.Tensor) -> torch.Tensor:
    buf = getattr(layer, name, None)
    if (
        buf is None
        or tuple(buf.shape) != tuple(reference.shape)
        or buf.dtype != reference.dtype
        or buf.device != reference.device
    ):
        buf = torch.empty_like(reference)
        setattr(layer, name, buf)
    buf.copy_(reference)
    return buf


def _qkv(attn: nn.Module, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len = int(hidden_states.shape[0])
    qkv = attn.qkv(hidden_states).reshape(seq_len, 3, attn.num_heads, attn.head_dim)
    query_states, key_states, value_states = qkv.unbind(dim=1)
    return query_states, key_states, value_states


def _qkv_part(attn: nn.Module, hidden_states: torch.Tensor, part: str) -> torch.Tensor:
    seq_len = int(hidden_states.shape[0])
    dim = int(getattr(attn, "dim", attn.num_heads * attn.head_dim))
    offsets = {"q": 0, "k": dim, "v": dim * 2}
    if part not in offsets:
        raise ValueError(f"Unknown qkv part: {part}")
    start = offsets[part]
    end = start + dim
    weight = attn.qkv.weight[start:end]
    bias = attn.qkv.bias[start:end] if attn.qkv.bias is not None else None
    states = torch.nn.functional.linear(hidden_states, weight, bias)
    return states.reshape(seq_len, attn.num_heads, attn.head_dim)


def _merge_heads(states: torch.Tensor) -> torch.Tensor:
    return states.reshape(states.shape[0], -1).contiguous()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_vision_rope(states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    orig_dtype = states.dtype
    states_f = states.float()
    cos_f = cos.unsqueeze(-2).float()
    sin_f = sin.unsqueeze(-2).float()
    out = (states_f * cos_f) + (_rotate_half(states_f) * sin_f)
    return out.to(orig_dtype)


def _apply_rope_pair(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    if position_embeddings is None:
        return query_states, key_states
    cos, sin = position_embeddings
    return _apply_vision_rope(query_states, cos, sin), _apply_vision_rope(key_states, cos, sin)


def _module_device(module: nn.Module) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _device_supports_flash_attention(device: torch.device) -> bool:
    if device.type != "cuda" or importlib.util.find_spec("flash_attn") is None:
        return False
    try:
        major, _minor = torch.cuda.get_device_capability(device)
    except Exception:  # noqa: BLE001 - device may be unavailable during import/tests.
        return False
    # flash-attn 2.x is reliable on Ampere+; Quadro RTX 8000/Turing falls back.
    return major >= 8


def _configure_qwen35_visual_attention_backend(visual_model: nn.Module) -> str:
    requested = str(
        getattr(visual_model, "_stc_requested_attention_backend", None)
        or __import__("os").environ.get("STC_QWEN35_VISION_ATTN", "auto")
    ).strip()
    if requested not in {"auto", "flash_attention_2", "sdpa", "eager"}:
        requested = "auto"

    device = _module_device(visual_model)
    backend = requested
    if requested == "auto":
        backend = "flash_attention_2" if _device_supports_flash_attention(device) else "sdpa"
    elif requested == "flash_attention_2" and not _device_supports_flash_attention(device):
        backend = "sdpa"

    config = getattr(visual_model, "config", None)
    if config is not None:
        setattr(config, "_attn_implementation", backend)
    visual_model._stc_resolved_attention_backend = backend
    return backend


def _attention_qwen35(
    attn: nn.Module,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
) -> torch.Tensor:
    # Qwen3.5 vision attention is non-causal. Use the model's native attention
    # interface so Ampere+ runs through flash-attn kernels instead of always
    # falling back to Python-level SDPA.
    query_heads = query_states.transpose(0, 1).unsqueeze(0)
    key_heads = key_states.transpose(0, 1).unsqueeze(0)
    value_heads = value_states.transpose(0, 1).unsqueeze(0)

    if _qwen35_mod is None:
        output = torch.nn.functional.scaled_dot_product_attention(
            query_heads,
            key_heads,
            value_heads,
            attn_mask=None,
            dropout_p=0.0 if not attn.training else float(getattr(attn, "attention_dropout", 0.0)),
            is_causal=False,
        )
        output = output.squeeze(0).transpose(0, 1).contiguous()
    else:
        impl = getattr(getattr(attn, "config", None), "_attn_implementation", None)
        if impl == "flash_attention_2" and not _device_supports_flash_attention(query_states.device):
            impl = "sdpa"
        attention_interface = _qwen35_mod.ALL_ATTENTION_FUNCTIONS.get_interface(
            impl,
            _qwen35_mod.eager_attention_forward,
        )
        output, _ = attention_interface(
            attn,
            query_heads,
            key_heads,
            value_heads,
            attention_mask=None,
            dropout=0.0 if not attn.training else float(getattr(attn, "attention_dropout", 0.0)),
            scaling=float(getattr(attn, "scaling", query_states.shape[-1] ** -0.5)),
            is_causal=False,
        )
        output = output.squeeze(0).contiguous()

    output = output.reshape(query_states.shape[0], -1)
    return attn.proj(output)


def _should_refresh_reference(
    layer: nn.Module,
    current_key_flat: torch.Tensor,
    chunk_idx: Optional[int] = None,
) -> bool:
    config = _layer_cache_config(layer)
    if config.strategy == "none":
        return True
    if not _has_reference(layer):
        return True
    if tuple(layer.reference_frame_key.shape) != tuple(current_key_flat.shape):
        return True
    cache = _layer_cache(layer)
    resolved_chunk_idx = int(getattr(cache, "chunk_idx", 1) if chunk_idx is None else chunk_idx)
    return resolved_chunk_idx % int(config.cache_interval) == 0


def _full_forward_and_cache_qwen35(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    residual = hidden_states
    hidden_states_ln1 = layer.norm1(hidden_states)
    attn = layer.attn

    query_states, key_states, value_states = _qkv(attn, hidden_states_ln1)
    key_flat = _merge_heads(key_states)
    value_flat = _merge_heads(value_states)
    _store_reference(layer, "reference_frame_key", key_flat)
    _store_reference(layer, "reference_frame_value", value_flat)

    query_states, key_states = _apply_rope_pair(query_states, key_states, position_embeddings)
    attn_output = _attention_qwen35(attn, query_states, key_states, value_states)
    hidden_states = residual + attn_output

    residual = hidden_states
    mlp_output = layer.mlp(layer.norm2(hidden_states))
    hidden_states = residual + mlp_output

    _store_reference(layer, "reference_frame_attn_out", attn_output)
    _store_reference(layer, "reference_frame_mlp_out", mlp_output)
    return hidden_states


def _selective_forward_qwen35(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    hidden_states_ln1: torch.Tensor,
    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]],
    key_flat: torch.Tensor,
    key_states: torch.Tensor,
    segment_idx: Optional[int] = None,
) -> torch.Tensor:
    cache = _layer_cache(layer)
    config = _layer_cache_config(layer)
    update_ratio = float(getattr(cache, "update_token_ratio", config.update_token_ratio))
    seq_len, embed_dim = hidden_states.shape
    attn = layer.attn

    share = bool(getattr(config, "share_selection", False))
    shared = None
    if share and not getattr(layer, "_stc_is_selector", True):
        if segment_idx is None:
            shared = getattr(cache, "shared_update_indices", None)
        else:
            packed_shared = getattr(cache, "packed_shared_update_indices", None)
            if isinstance(packed_shared, dict):
                shared = packed_shared.get(int(segment_idx))
    if shared is not None:
        update_indices = shared.to(device=hidden_states.device)
    else:
        update_indices = select_dynamic_token_indices(
            key_flat.unsqueeze(0),
            layer.reference_frame_key,
            update_ratio=update_ratio,
            metric=config.selector_metric,
        )[0]
        if share:
            if segment_idx is None:
                cache.shared_update_indices = update_indices.detach()
            else:
                packed_shared = getattr(cache, "packed_shared_update_indices", None)
                if not isinstance(packed_shared, dict):
                    packed_shared = {}
                    cache.packed_shared_update_indices = packed_shared
                packed_shared[int(segment_idx)] = update_indices.detach()

    tokens_to_update = hidden_states_ln1.index_select(0, update_indices)
    query_selected = _qkv_part(attn, tokens_to_update, "q")
    value_selected = _qkv_part(attn, tokens_to_update, "v")

    value_flat = _filled_buffer(layer, "_stc_buf_value", layer.reference_frame_value)
    value_flat.index_copy_(0, update_indices, _merge_heads(value_selected))
    value_states_mixed = value_flat.view(seq_len, attn.num_heads, attn.head_dim)

    if position_embeddings is not None:
        cos, sin = position_embeddings
        query_selected = _apply_vision_rope(
            query_selected,
            cos.index_select(0, update_indices),
            sin.index_select(0, update_indices),
        )
        key_states = _apply_vision_rope(key_states, cos, sin)

    attn_output_selected = _attention_qwen35(
        attn,
        query_selected,
        key_states,
        value_states_mixed,
    )

    attn_output = _filled_buffer(layer, "_stc_buf_attn", layer.reference_frame_attn_out)
    attn_output.index_copy_(0, update_indices, attn_output_selected)

    hidden_states = hidden_states + attn_output
    hidden_states_ln2 = layer.norm2(hidden_states)
    mlp_selected = layer.mlp(hidden_states_ln2.index_select(0, update_indices))
    mlp_output = _filled_buffer(layer, "_stc_buf_mlp", layer.reference_frame_mlp_out)
    mlp_output.index_copy_(0, update_indices, mlp_selected)
    return hidden_states + mlp_output



def _segment_bounds_from_cu_seqlens(
    cu_seqlens: Optional[torch.Tensor],
    total_tokens: int,
) -> Optional[list[tuple[int, int]]]:
    if cu_seqlens is None or not torch.is_tensor(cu_seqlens) or cu_seqlens.numel() <= 2:
        return None
    values = [int(v) for v in cu_seqlens.detach().cpu().tolist()]
    if not values or values[0] != 0 or values[-1] != int(total_tokens):
        return None
    bounds = [(start, end) for start, end in zip(values[:-1], values[1:]) if end > start]
    return bounds if len(bounds) > 1 else None


def _slice_position_embeddings(
    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]],
    start: int,
    end: int,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    if position_embeddings is None:
        return None
    cos, sin = position_embeddings
    return cos[start:end], sin[start:end]


def _packed_chunk_indices(cache: STCCache, num_segments: int) -> list[int]:
    raw = getattr(cache, "packed_chunk_indices", None)
    if isinstance(raw, (list, tuple)) and len(raw) >= num_segments:
        return [int(v) for v in raw[:num_segments]]
    start = int(getattr(cache, "chunk_idx", 0))
    return list(range(start, start + num_segments))

def forward_with_selective_key_recompute_qwen35(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    rotary_pos_emb: Optional[torch.Tensor] = None,
    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs: Any,
) -> torch.Tensor:
    del rotary_pos_emb, kwargs
    bounds = _segment_bounds_from_cu_seqlens(cu_seqlens, int(hidden_states.shape[0]))
    if bounds is not None:
        cache = _layer_cache(layer)
        chunk_indices = _packed_chunk_indices(cache, len(bounds))
        outputs: list[torch.Tensor] = []
        for segment_idx, ((start, end), chunk_idx) in enumerate(zip(bounds, chunk_indices)):
            segment = hidden_states[start:end]
            segment_pos = _slice_position_embeddings(position_embeddings, start, end)
            hidden_states_ln1 = layer.norm1(segment)
            key_states = _qkv_part(layer.attn, hidden_states_ln1, "k")
            key_flat = _merge_heads(key_states)
            if _should_refresh_reference(layer, key_flat, chunk_idx=chunk_idx):
                out = _full_forward_and_cache_qwen35(layer, segment, segment_pos)
            else:
                out = _selective_forward_qwen35(
                    layer,
                    segment,
                    hidden_states_ln1,
                    segment_pos,
                    key_flat,
                    key_states,
                    segment_idx=segment_idx,
                )
            outputs.append(out)
        return torch.cat(outputs, dim=0)

    hidden_states_ln1 = layer.norm1(hidden_states)
    key_states = _qkv_part(layer.attn, hidden_states_ln1, "k")
    key_flat = _merge_heads(key_states)
    if _should_refresh_reference(layer, key_flat):
        return _full_forward_and_cache_qwen35(layer, hidden_states, position_embeddings)
    return _selective_forward_qwen35(
        layer,
        hidden_states,
        hidden_states_ln1,
        position_embeddings,
        key_flat,
        key_states,
    )


def _advance_qwen35_cache(cache: STCCache, chunk_idx: int, update_token_ratio: float) -> None:
    cache.reset_for_chunk(chunk_idx, update_token_ratio)
    if hasattr(cache, "shared_update_indices"):
        delattr(cache, "shared_update_indices")


def _concat_visual_outputs(outputs: list[Any]) -> BaseModelOutputWithPooling:
    last_hidden = []
    pooled = []
    for out in outputs:
        if hasattr(out, "last_hidden_state") and hasattr(out, "pooler_output"):
            last_hidden.append(out.last_hidden_state)
            pooled.append(out.pooler_output)
        elif isinstance(out, (tuple, list)) and len(out) >= 2:
            last_hidden.append(out[0])
            pooled.append(out[1])
        else:
            pooled_tensor = out[0] if isinstance(out, (tuple, list)) else out
            last_hidden.append(pooled_tensor)
            pooled.append(pooled_tensor)
    return BaseModelOutputWithPooling(
        last_hidden_state=torch.cat(last_hidden, dim=0),
        pooler_output=torch.cat(pooled, dim=0),
    )



def _frame_lengths_from_grid_thw(grid_thw: Optional[torch.Tensor]) -> Optional[list[int]]:
    if grid_thw is None or not torch.is_tensor(grid_thw) or grid_thw.ndim != 2 or grid_thw.shape[0] == 0:
        return None
    # Match Qwen3.5VisionModel.forward: cu_seqlens is built from one sequence
    # per temporal frame with length H*W before spatial merge.
    lengths = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    return [int(v) for v in lengths.detach().cpu().tolist()]


def _qwen35_packed_visual_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    grid_thw: torch.Tensor,
    **kwargs: Any,
) -> BaseModelOutputWithPooling:
    old_forward = self._stc_old_visual_forward
    cache: STCCache = self._stc_cache
    ratio = float(self._stc_update_token_ratio)
    lengths = _frame_lengths_from_grid_thw(grid_thw)
    if lengths is None or sum(lengths) != int(hidden_states.shape[0]):
        _advance_qwen35_cache(cache, int(self._stc_chunk_idx), ratio)
        self._stc_chunk_idx += 1
        return old_forward(hidden_states, grid_thw=grid_thw, **kwargs)

    start_chunk = int(self._stc_chunk_idx)
    cache.reset_for_chunk(start_chunk, ratio)
    cache.packed_chunk_indices = list(range(start_chunk, start_chunk + len(lengths)))
    cache.packed_shared_update_indices = {}
    try:
        return old_forward(hidden_states, grid_thw=grid_thw, **kwargs)
    finally:
        self._stc_chunk_idx = start_chunk + len(lengths)
        for attr in ("packed_chunk_indices", "packed_shared_update_indices"):
            if hasattr(cache, attr):
                delattr(cache, attr)

def _qwen35_streaming_visual_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    grid_thw: torch.Tensor,
    **kwargs: Any,
) -> BaseModelOutputWithPooling:
    old_forward = self._stc_old_visual_forward
    cache: STCCache = self._stc_cache
    ratio = float(self._stc_update_token_ratio)

    if grid_thw is None or not torch.is_tensor(grid_thw) or grid_thw.ndim != 2 or grid_thw.shape[0] <= 1:
        _advance_qwen35_cache(cache, int(self._stc_chunk_idx), ratio)
        self._stc_chunk_idx += 1
        return old_forward(hidden_states, grid_thw=grid_thw, **kwargs)

    lengths = grid_thw.prod(dim=1).detach().cpu().tolist()
    if int(sum(lengths)) != int(hidden_states.shape[0]):
        _advance_qwen35_cache(cache, int(self._stc_chunk_idx), ratio)
        self._stc_chunk_idx += 1
        return old_forward(hidden_states, grid_thw=grid_thw, **kwargs)

    outputs: list[Any] = []
    offset = 0
    for length, grid in zip(lengths, grid_thw):
        chunk = hidden_states[offset : offset + int(length)]
        offset += int(length)
        _advance_qwen35_cache(cache, int(self._stc_chunk_idx), ratio)
        self._stc_chunk_idx += 1
        outputs.append(old_forward(chunk, grid_thw=grid.unsqueeze(0), **kwargs))
    return _concat_visual_outputs(outputs)


def register_qwen35_stc_cacher(
    visual_model: nn.Module,
    *,
    cache: Optional[STCCache] = None,
    config: Optional[CacheConfig] = None,
    overwrite: bool = False,
) -> nn.Module:
    """Patch Qwen3.5 ``visual`` with packed STC-Cacher."""

    resolved_cache = cache if cache is not None else default_cache()
    resolved_config = config if config is not None else default_config().cache
    if not hasattr(visual_model, "blocks"):
        raise AttributeError("Expected Qwen3.5 visual model with `.blocks`")

    for idx, layer in enumerate(visual_model.blocks):
        if hasattr(layer, "_stc_old_forward") and not overwrite:
            continue
        layer._stc_old_forward = layer.forward
        layer._stc_cache = resolved_cache
        layer._stc_config = resolved_config
        layer._stc_is_selector = idx == 0
        layer.forward = types.MethodType(forward_with_selective_key_recompute_qwen35, layer)

    visual_model._stc_cache = resolved_cache
    visual_model._stc_chunk_idx = 0
    visual_model._stc_update_token_ratio = resolved_config.update_token_ratio
    _configure_qwen35_visual_attention_backend(visual_model)
    if not hasattr(visual_model, "_stc_old_visual_forward") or overwrite:
        visual_model._stc_old_visual_forward = visual_model.forward
        visual_model.forward = types.MethodType(_qwen35_packed_visual_forward, visual_model)
    _advance_qwen35_cache(resolved_cache, 0, resolved_config.update_token_ratio)
    return visual_model


def _compress_variable_frame(
    pruner: STCPruner,
    frame_features: torch.Tensor,
    token_budget: int,
) -> torch.Tensor:
    if frame_features.ndim != 2:
        raise ValueError("frame_features must have shape [tokens, channels]")
    source_tokens = int(frame_features.shape[0])
    keep = max(1, min(int(token_budget), source_tokens))
    if keep == source_tokens:
        return frame_features

    # STCPruner's public API expects a fixed model spec.  Qwen3.5-VL has
    # dynamic patch grids, so we reuse the same scoring internals with a
    # per-frame source length and reset the temporal anchor when the grid
    # changes.
    if pruner.past_memory_mean_token and int(pruner.past_memory_mean_token[-1].shape[1]) != source_tokens:
        pruner.reset()
    selected_features = pruner._select_feature_channels(frame_features)
    reshaped = selected_features.view(1, source_tokens, -1)
    memory_mean_token = pruner._update_memory(reshaped)
    scores, largest = pruner._score(reshaped, memory_mean_token, pruner.config.prune_strategy)
    _, indices = torch.topk(scores[0], k=keep, largest=largest)
    indices = indices.sort().values
    return frame_features.index_select(0, indices)


def _get_image_features_stc(
    self: nn.Module,
    pixel_values: torch.FloatTensor,
    image_grid_thw: Optional[torch.LongTensor] = None,
    **kwargs: Any,
) -> BaseModelOutputWithPooling:
    pixel_values = pixel_values.type(self.visual.dtype)
    kwargs.pop("return_dict", None)
    vision_output: BaseModelOutputWithPooling = self.visual(
        pixel_values,
        grid_thw=image_grid_thw,
        return_dict=True,
        **kwargs,
    )
    image_embeds = vision_output.pooler_output

    if image_grid_thw is None:
        pieces = (image_embeds,)
    else:
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        pieces = torch.split(image_embeds, split_sizes)

    pruner: STCPruner = self._stc_pruner
    token_budget = int(self._stc_model_config.token_per_frame)
    compressed = tuple(_compress_variable_frame(pruner, piece, token_budget) for piece in pieces)
    vision_output.pooler_output = compressed
    return vision_output


def _get_video_features_stc(
    self: nn.Module,
    pixel_values_videos: torch.FloatTensor,
    video_grid_thw: Optional[torch.LongTensor] = None,
    **kwargs: Any,
) -> BaseModelOutputWithPooling:
    return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)


def enable_qwen35_stc_pruner(
    qwen35_model: nn.Module,
    *,
    config: Optional[ModelConfig] = None,
    overwrite: bool = False,
) -> nn.Module:
    """Patch Qwen3.5 feature extraction to return pruned per-frame embeddings."""

    model = getattr(qwen35_model, "model", qwen35_model)
    resolved_config = config if config is not None else default_config().model
    if not hasattr(model, "visual"):
        raise AttributeError("Expected Qwen3.5 model or `.model` with `.visual`")
    if hasattr(model, "_stc_old_get_image_features") and not overwrite:
        model._stc_model_config = resolved_config
        return model
    model._stc_old_get_image_features = model.get_image_features
    model._stc_old_get_video_features = model.get_video_features
    model._stc_pruner = STCPruner(resolved_config)
    model._stc_model_config = resolved_config
    model.get_image_features = types.MethodType(_get_image_features_stc, model)
    model.get_video_features = types.MethodType(_get_video_features_stc, model)
    return model


def enable_qwen35_stc_fast_path(
    qwen35_model: nn.Module,
    *,
    cache_config: Optional[CacheConfig] = None,
    model_config: Optional[ModelConfig] = None,
    cache: Optional[STCCache] = None,
    overwrite: bool = False,
) -> nn.Module:
    """Enable Qwen3.5 feature-extraction fast path: STC-Cacher + STC-Pruner."""

    model = getattr(qwen35_model, "model", qwen35_model)
    cfg = default_config()
    resolved_cache_config = cache_config if cache_config is not None else cfg.cache
    resolved_model_config = model_config if model_config is not None else cfg.model
    register_qwen35_stc_cacher(
        model.visual,
        cache=cache,
        config=resolved_cache_config,
        overwrite=overwrite,
    )
    enable_qwen35_stc_pruner(model, config=resolved_model_config, overwrite=overwrite)
    return qwen35_model


def reset_qwen35_stc_state(qwen35_model: nn.Module) -> None:
    model = getattr(qwen35_model, "model", qwen35_model)
    pruner = getattr(model, "_stc_pruner", None)
    if pruner is not None:
        pruner.reset()
    visual = getattr(model, "visual", None)
    if visual is not None and hasattr(visual, "_stc_cache"):
        visual._stc_chunk_idx = 0
        _advance_qwen35_cache(
            visual._stc_cache,
            0,
            float(getattr(visual, "_stc_update_token_ratio", default_config().cache.update_token_ratio)),
        )
