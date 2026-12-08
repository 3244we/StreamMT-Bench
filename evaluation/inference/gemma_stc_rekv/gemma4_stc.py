"""STC (STC-Cacher + STC-Pruner) for the Gemma4 vision tower and audio tokens.

Adaptation of ``STC/stc/integrations/qwen35_vl.py`` (the integration used by the
Qwen3.5/3.8 STC-ReKV runner) to Gemma4-12B:

- STC-Cacher: every ``Gemma4VisionEncoderLayer`` gets the selective-recompute
  forward. Frames are one STC chunk each, in stream order. On chunks with
  ``chunk_idx % cache_interval == 0`` the layer runs fully and stores the
  reference key / value / attention output / MLP output; on the other chunks
  only the ``update_token_ratio`` tokens whose pre-RoPE keys differ most from
  the reference are recomputed (queries, values, attention rows, MLP), the rest
  reuse the reference. Layer 0 selects the tokens and shares the selection with
  the later layers of the same frame (``share_selection``), as in the Qwen3.5 integration.
  The Gemma layer layout (sandwich norms, q/k/v RMSNorm, 2-D RoPE) is followed
  exactly; padding patches are left out of the computation, which matches the
  native padding mask.
- STC-Pruner: per-frame visual soft tokens (language-model space, the output of
  ``get_image_features``) are reduced with the same ``_compress_variable_frame``
  the Qwen3.5 integration uses. Audio soft tokens of each block go through a separate
  pruner instance with the same algorithm, replacing the average pooling of the
  ReKV runner.

The Cacher is visual only, as in STC: it relies on the same patch position
being comparable across consecutive frames, and the audio clips of consecutive
blocks are disjoint stretches of time with no such correspondence.

Checkpoint note: the Gemma4-12B checkpoint used in the experiments is
``gemma4_unified`` (``Gemma4UnifiedForConditionalGeneration``). Its vision side
is the encoder-free ``Gemma4UnifiedVisionEmbedder`` (per-patch LayerNorm ->
Dense -> LayerNorm -> positional embedding -> projection, no attention, no
token interaction). STC-Cacher caches ViT layer activations, so there is
nothing for it to cache there: ``cacher_mode_for(model)`` resolves ``auto`` to
``not_applicable_encoder_free`` and only the Pruner runs. The selective-recompute
Cacher below applies to Gemma4 checkpoints that do have a vision encoder
(``model.vision_tower.encoder.layers``).
"""

from __future__ import annotations

import types
from typing import Any, Optional

import torch
from torch import nn

from stc.cacher.state import STCCache
from stc.config import CacheConfig, ModelConfig
from stc.core.selectors import select_dynamic_token_indices
from stc.integrations.qwen35_vl import _compress_variable_frame
from stc.pruner import STCPruner

_REFERENCE_ATTRS = (
    "reference_frame_key",
    "reference_frame_value",
    "reference_frame_attn_out",
    "reference_frame_mlp_out",
)


def _gemma4_mod():
    from transformers.models.gemma4 import modeling_gemma4

    return modeling_gemma4


# ---------------------------------------------------------------------------
# Attention pieces (Gemma4VisionAttention, one frame, no padding)
# ---------------------------------------------------------------------------


def _project(attn: nn.Module, proj: nn.Module, norm: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """q/k/v projection plus its RMSNorm: [tokens, hidden] -> [tokens, heads, head_dim]."""
    states = proj(hidden).view(int(hidden.shape[0]), -1, int(attn.head_dim))
    return norm(states)


def _rope(states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """2-D RoPE for [tokens, heads, head_dim] with cos/sin [tokens, head_dim] and positions [tokens, 2]."""
    mod = _gemma4_mod()
    return mod.apply_multidimensional_rope(states[None], cos[None], sin[None], positions[None], unsqueeze_dim=2)[0]


def _attention(attn: nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Bidirectional attention; query [q, H, d], key/value [k, Hkv, d] -> o_proj output [q, hidden]."""
    mod = _gemma4_mod()
    groups = int(attn.num_key_value_groups)
    q = query.transpose(0, 1)[None]
    k = mod.repeat_kv(key.transpose(0, 1)[None], groups)
    v = mod.repeat_kv(value.transpose(0, 1)[None], groups)
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, scale=float(attn.scaling))
    out = out[0].transpose(0, 1).reshape(int(query.shape[0]), -1)
    return attn.o_proj(out)


def _store(layer: nn.Module, name: str, tensor: torch.Tensor) -> None:
    setattr(layer, name, tensor.detach().clone())


def _has_reference(layer: nn.Module) -> bool:
    return all(getattr(layer, name, None) is not None for name in _REFERENCE_ATTRS)


# ---------------------------------------------------------------------------
# Layer forwards
# ---------------------------------------------------------------------------


def _full_frame(layer: nn.Module, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    attn = layer.self_attn
    normed = layer.input_layernorm(hidden)
    query = _project(attn, attn.q_proj, attn.q_norm, normed)
    key = _project(attn, attn.k_proj, attn.k_norm, normed)
    value = _project(attn, attn.v_proj, attn.v_norm, normed)
    _store(layer, "reference_frame_key", key.reshape(int(key.shape[0]), -1))
    _store(layer, "reference_frame_value", value)
    attn_out = layer.post_attention_layernorm(
        _attention(attn, _rope(query, cos, sin, positions), _rope(key, cos, sin, positions), value)
    )
    hidden = hidden + attn_out
    mlp_out = layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(hidden)))
    _store(layer, "reference_frame_attn_out", attn_out)
    _store(layer, "reference_frame_mlp_out", mlp_out)
    return hidden + mlp_out


def _selective_frame(
    layer: nn.Module,
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    frame_slot: int,
) -> torch.Tensor:
    attn = layer.self_attn
    cache: STCCache = layer._stc_cache
    config: CacheConfig = layer._stc_config
    normed = layer.input_layernorm(hidden)
    key = _project(attn, attn.k_proj, attn.k_norm, normed)
    key_flat = key.reshape(int(key.shape[0]), -1)

    shared = cache.gemma4_shared_update_indices
    if config.share_selection and not layer._stc_is_selector and frame_slot in shared:
        update = shared[frame_slot].to(hidden.device)
    else:
        update = select_dynamic_token_indices(
            key_flat.unsqueeze(0),
            layer.reference_frame_key,
            update_ratio=float(cache.update_token_ratio),
            metric=config.selector_metric,
        )[0]
        if config.share_selection:
            shared[frame_slot] = update.detach()

    selected = normed.index_select(0, update)
    query_sel = _project(attn, attn.q_proj, attn.q_norm, selected)
    value = layer.reference_frame_value.clone()
    value.index_copy_(0, update, _project(attn, attn.v_proj, attn.v_norm, selected))
    query_sel = _rope(query_sel, cos.index_select(0, update), sin.index_select(0, update), positions.index_select(0, update))
    attn_sel = layer.post_attention_layernorm(_attention(attn, query_sel, _rope(key, cos, sin, positions), value))
    attn_out = layer.reference_frame_attn_out.clone()
    attn_out.index_copy_(0, update, attn_sel)

    hidden = hidden + attn_out
    mlp_sel = layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(hidden.index_select(0, update))))
    mlp_out = layer.reference_frame_mlp_out.clone()
    mlp_out.index_copy_(0, update, mlp_sel)
    return hidden + mlp_out


def _refresh(layer: nn.Module, num_tokens: int, chunk_idx: int) -> bool:
    config: CacheConfig = layer._stc_config
    if config.strategy == "none" or not _has_reference(layer):
        return True
    if int(layer.reference_frame_key.shape[0]) != int(num_tokens):
        return True
    return int(chunk_idx) % int(config.cache_interval) == 0


def gemma4_stc_layer_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: Optional[tuple] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Selective-recompute replacement for ``Gemma4VisionEncoderLayer.forward``.

    Frames of the batch are processed in order, each as its own STC chunk.
    Padding patches (position (-1, -1)) are excluded from the computation and
    left unchanged: the native layer masks them as keys and the pooler drops
    them, so the valid tokens see exactly what they see natively.
    """
    del attention_mask, kwargs
    if position_ids is None or position_embeddings is None:
        raise RuntimeError("Gemma4 STC-Cacher needs position_ids and position_embeddings.")
    cos, sin = position_embeddings
    chunk_indices = self._stc_cache.gemma4_chunk_indices
    if len(chunk_indices) != int(hidden_states.shape[0]):
        raise RuntimeError("Gemma4 STC-Cacher: chunk indices were not set for this vision batch.")
    output = hidden_states.clone()
    valid_all = ~(position_ids == -1).all(dim=-1)
    for slot, chunk_idx in enumerate(chunk_indices):
        valid = valid_all[slot].nonzero(as_tuple=True)[0]
        hidden = hidden_states[slot].index_select(0, valid)
        frame_cos = cos[slot].index_select(0, valid)
        frame_sin = sin[slot].index_select(0, valid)
        positions = position_ids[slot].index_select(0, valid)
        if _refresh(self, int(valid.numel()), chunk_idx):
            out = _full_frame(self, hidden, frame_cos, frame_sin, positions)
        else:
            out = _selective_frame(self, hidden, frame_cos, frame_sin, positions, slot)
        output[slot].index_copy_(0, valid, out.to(output.dtype))
    return output


def _vision_forward(self: nn.Module, pixel_values: torch.Tensor, pixel_position_ids: torch.Tensor, **kwargs: Any) -> Any:
    """Assign one STC chunk index per frame of the batch, then run the vision tower."""
    cache: STCCache = self._stc_cache
    start = int(self._stc_chunk_idx)
    batch = int(pixel_values.shape[0])
    cache.gemma4_chunk_indices = list(range(start, start + batch))
    cache.gemma4_shared_update_indices = {}
    cache.reset_for_chunk(start, float(self._stc_update_token_ratio))
    try:
        return self._stc_old_forward(pixel_values, pixel_position_ids, **kwargs)
    finally:
        self._stc_chunk_idx = start + batch
        cache.gemma4_chunk_indices = []
        cache.gemma4_shared_update_indices = {}


def _vision_tower(model: nn.Module) -> Optional[nn.Module]:
    inner = getattr(model, "model", model)
    tower = getattr(inner, "vision_tower", None)
    if tower is None or not hasattr(getattr(tower, "encoder", None), "layers"):
        return None
    return tower


def vision_architecture(model: nn.Module) -> str:
    """'vision_encoder' (Gemma4VisionModel), 'encoder_free' (Gemma4Unified embed_vision) or 'unknown'."""
    if _vision_tower(model) is not None:
        return "vision_encoder"
    inner = getattr(model, "model", model)
    embed = getattr(inner, "embed_vision", None)
    if embed is not None and type(embed).__name__ == "Gemma4UnifiedVisionEmbedder":
        return "encoder_free"
    return "unknown"


def cacher_mode_for(model: nn.Module, requested: str) -> str:
    """Resolve the requested Cacher mode against the loaded checkpoint."""
    arch = vision_architecture(model)
    if requested == "none":
        return "none"
    if requested == "auto":
        if arch == "vision_encoder":
            return "gemma4_selective"
        if arch == "encoder_free":
            return "not_applicable_encoder_free"
        raise RuntimeError(f"Unrecognised Gemma4 vision architecture for STC-Cacher: {arch}")
    if requested == "gemma4_selective":
        if arch != "vision_encoder":
            raise RuntimeError(
                "gemma4_selective needs a Gemma4 vision encoder (model.vision_tower.encoder.layers); "
                f"this checkpoint's vision side is {arch!r}. Use --stc-cacher-mode auto or none."
            )
        return "gemma4_selective"
    raise ValueError(f"Unknown STC-Cacher mode: {requested}")


def register_gemma4_stc_cacher(model: nn.Module, config: CacheConfig) -> nn.Module:
    tower = _vision_tower(model)
    if tower is None:
        raise AttributeError("STC-Cacher needs model.vision_tower.encoder.layers (a Gemma4 vision encoder)")
    if hasattr(tower, "_stc_old_forward"):
        return tower
    cache = STCCache(chunk_idx=0, update_token_ratio=float(config.update_token_ratio))
    cache.gemma4_chunk_indices = []
    cache.gemma4_shared_update_indices = {}
    for idx, layer in enumerate(tower.encoder.layers):
        layer._stc_old_forward = layer.forward
        layer._stc_cache = cache
        layer._stc_config = config
        layer._stc_is_selector = idx == 0
        for name in _REFERENCE_ATTRS:
            setattr(layer, name, None)
        layer.forward = types.MethodType(gemma4_stc_layer_forward, layer)
    tower._stc_cache = cache
    tower._stc_chunk_idx = 0
    tower._stc_update_token_ratio = float(config.update_token_ratio)
    tower._stc_old_forward = tower.forward
    tower.forward = types.MethodType(_vision_forward, tower)
    return tower


class Gemma4STC:
    """STC state for one Gemma4 model: vision Cacher plus visual / audio Pruners."""

    def __init__(
        self,
        model: nn.Module,
        *,
        cache_config: CacheConfig,
        model_config: ModelConfig,
        cacher_mode: str,
        audio_pruner: bool,
    ) -> None:
        self.model = model
        self.cache_config = cache_config
        self.model_config = model_config
        self.cacher_mode = cacher_mode_for(model, cacher_mode)
        self.cacher = self.cacher_mode == "gemma4_selective"
        self.vision_architecture = vision_architecture(model)
        self.tower = register_gemma4_stc_cacher(model, cache_config) if self.cacher else None
        self.visual_pruner = STCPruner(model_config)
        self.audio_pruner = STCPruner(model_config) if audio_pruner else None
        self.audio_pruner_enabled = bool(audio_pruner)
        self.reset_count = 0
        self.visual_pruner_calls = 0
        self.audio_pruner_calls = 0

    def reset(self) -> None:
        """New stream (dialogue): fresh pruner anchors and cacher references."""
        self.reset_count += 1
        self.visual_pruner_calls = 0
        self.audio_pruner_calls = 0
        self.visual_pruner.reset()
        if self.audio_pruner is not None:
            self.audio_pruner.reset()
        if self.tower is not None:
            self.tower._stc_chunk_idx = 0
            self.tower._stc_cache.reset_for_chunk(0, float(self.cache_config.update_token_ratio))
            for layer in self.tower.encoder.layers:
                for name in _REFERENCE_ATTRS:
                    setattr(layer, name, None)

    def prune_visual(self, frame_tokens: torch.Tensor, budget: int) -> torch.Tensor:
        self.visual_pruner_calls += 1
        return _compress_variable_frame(self.visual_pruner, frame_tokens, int(budget))

    def prune_audio(self, audio_tokens: torch.Tensor, budget: int) -> torch.Tensor:
        if self.audio_pruner is None:
            raise RuntimeError("audio pruner disabled")
        self.audio_pruner_calls += 1
        return _compress_variable_frame(self.audio_pruner, audio_tokens, int(budget))

    def describe(self) -> dict:
        return {
            "vision_chunks": int(self.tower._stc_chunk_idx) if self.tower is not None else 0,
            "visual_pruner_calls": self.visual_pruner_calls,
            "audio_pruner_calls": self.audio_pruner_calls,
            "dialogue_reset_count": self.reset_count,
            "pruner_source": _compress_variable_frame.__code__.co_filename,
            "cacher": self.cacher_mode,
            "vision_architecture": self.vision_architecture,
            "visual_pruner": True,
            "audio_pruner": self.audio_pruner_enabled,
            "cache": {
                "strategy": self.cache_config.strategy,
                "update_token_ratio": self.cache_config.update_token_ratio,
                "cache_interval": self.cache_config.cache_interval,
                "selector_metric": self.cache_config.selector_metric,
                "share_selection": self.cache_config.share_selection,
            },
            "model": {
                "token_per_frame": self.model_config.token_per_frame,
                "prune_strategy": self.model_config.prune_strategy,
                "channel_keep_ratio": self.model_config.channel_keep_ratio,
                "spatial_temporal_alpha": self.model_config.spatial_temporal_alpha,
            },
            "pruner_anchor": "qwen_port_compress_variable_frame",
        }
