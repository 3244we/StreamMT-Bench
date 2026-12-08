"""Shared components of the ReKV-family runners in this folder.

The entry points here import the base runners under ``rekv_fair/`` (or the
modules they build on) and patch them with three components:

1. Retrieved-KV attention mask. The answer prefill runs on a fresh cache, so
   Transformers does not build a causal mask (``attention_mask=None``) and SDPA
   would use ``is_causal=True``, whose mask is aligned to the top-left once
   memory keys are prepended inside attention. An explicit mask is therefore
   built: memory fully visible, current tokens causal (bottom-right aligned).
2. Per-layer retrieval. Each full-attention layer keeps its own top-k blocks,
   as in ReKV, rather than sharing the selection of the first full-attention layer.
3. Chat-template continuation prompt. The init prompt is the model's own chat
   template up to the user content, memory sits inside the user turn, and the
   suffix is the template's closing user turn plus generation prompt.
"""

from __future__ import annotations

import functools
from types import MethodType
from typing import Any, Dict, List, Optional, Tuple

import torch

REKV_VERSION = "rekv_kv_v1"
SYSTEM_TEXT = (
    "You are a video question answering assistant. Answer directly and concisely "
    "from the video evidence available to you."
)
_PLACEHOLDER = "<<<REKV_MEMORY_AND_QUESTION>>>"


def chat_template_split(tokenizer: Any, system_text: Optional[str] = SYSTEM_TEXT) -> Tuple[str, str]:
    """Render the native chat template around a placeholder user message.

    Returns ``(prefix, suffix)``: ``prefix`` ends where the user content starts,
    ``suffix`` closes the user turn and opens the assistant turn (thinking off).
    ``system_text=None`` renders a user-only conversation.
    """
    messages = [{"role": "user", "content": _PLACEHOLDER}]
    if system_text is not None:
        messages.insert(0, {"role": "system", "content": system_text})
    rendered = None
    for kwargs in ({"enable_thinking": False}, {}):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **kwargs,
            )
            break
        except TypeError:
            continue
    if not isinstance(rendered, str) or rendered.count(_PLACEHOLDER) != 1:
        raise RuntimeError(f"Chat template did not render a single placeholder: {rendered!r}")
    prefix, suffix = rendered.split(_PLACEHOLDER)
    return prefix, suffix


def memory_attention_mask(
    attention_mask: Optional[torch.Tensor],
    *,
    batch: int,
    q_len: int,
    current_kv_len: int,
    memory_len: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Mask for keys laid out as ``[memory | current cache + new tokens]``.

    Memory is visible to every query. Current keys follow the usual causal rule
    aligned to the bottom-right (the last query sees every current key).
    """
    if memory_len <= 0:
        return attention_mask
    if attention_mask is None:
        if q_len == 1:
            return None
        current = torch.ones(q_len, current_kv_len, dtype=torch.bool, device=device).tril(
            diagonal=current_kv_len - q_len
        )
        memory = torch.ones(q_len, memory_len, dtype=torch.bool, device=device)
        return torch.cat([memory, current], dim=-1)[None, None].expand(batch, 1, -1, -1)
    if attention_mask.dtype == torch.bool:
        visible = torch.ones(
            *attention_mask.shape[:-1], memory_len, dtype=torch.bool, device=attention_mask.device
        )
    else:
        visible = torch.zeros(
            *attention_mask.shape[:-1], memory_len, dtype=attention_mask.dtype, device=attention_mask.device
        )
    return torch.cat([visible, attention_mask], dim=-1)


def _enable_qwen35_retrieved_kv_attention_masked(module: Any, model: Any) -> None:
    """Qwen3.5 retrieved-KV attention with the explicit memory mask (``memory_attention_mask``)."""
    if getattr(model, "_rekv_retrieved_kv_attention", False):
        return

    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen35_mod

    language_model = module.language_model

    def rotate_with_positions(attn: Any, tensor: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        positions = positions.to(device=tensor.device)
        cos, sin = attn._rekv_rotary_emb(tensor, positions)
        cos = cos.to(device=tensor.device, dtype=tensor.dtype).unsqueeze(1)
        sin = sin.to(device=tensor.device, dtype=tensor.dtype).unsqueeze(1)
        rotary_dim = cos.shape[-1]
        tensor_rot, tensor_pass = tensor[..., :rotary_dim], tensor[..., rotary_dim:]
        tensor_embed = (tensor_rot * cos) + (qwen35_mod.rotate_half(tensor_rot) * sin)
        return torch.cat([tensor_embed, tensor_pass], dim=-1)

    def attention_forward(
        self: Any,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Any = None,
        cache_position: Optional[torch.LongTensor] = None,
        retrieved_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        pre_rope_key_states = key_states

        if getattr(self, "_rekv_capture_query_rep", False):
            self._rekv_query_rep = query_states.detach().float().mean(dim=2).reshape(query_states.shape[0], -1).cpu()

        if getattr(self, "_rekv_capture_pre_rope_kv", False):
            self._rekv_pre_rope_kv = (pre_rope_key_states.detach(), value_states.detach())

        memory = retrieved_kv.get(self.layer_idx) if retrieved_kv is not None else None
        memory_length = 0 if memory is None else int(memory[0].shape[-2])

        if memory is None:
            cos, sin = position_embeddings
            query_states, key_states = qwen35_mod.apply_rotary_pos_emb(query_states, key_states, cos, sin)
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        else:
            past_length = past_key_values.get_seq_length(self.layer_idx) if past_key_values is not None else 0
            current_start = memory_length + int(past_length)
            current_positions = torch.arange(
                current_start,
                current_start + key_states.shape[-2],
                dtype=torch.long,
                device=key_states.device,
            )[None, :]
            query_states = rotate_with_positions(self, query_states, current_positions)
            key_states = rotate_with_positions(self, key_states, current_positions)
            cache_kwargs = {"sin": None, "cos": None, "cache_position": cache_position}

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        if memory is not None:
            retrieved_key, retrieved_value = memory
            retrieved_key = retrieved_key.to(device=key_states.device, dtype=key_states.dtype)
            retrieved_value = retrieved_value.to(device=value_states.device, dtype=value_states.dtype)
            if retrieved_key.shape[0] != key_states.shape[0]:
                retrieved_key = retrieved_key.expand(key_states.shape[0], -1, -1, -1)
                retrieved_value = retrieved_value.expand(value_states.shape[0], -1, -1, -1)
            memory_positions = torch.arange(memory_length, dtype=torch.long, device=key_states.device)[None, :]
            retrieved_key = rotate_with_positions(self, retrieved_key, memory_positions)
            current_kv_len = int(key_states.shape[-2])
            key_states = torch.cat([retrieved_key, key_states], dim=2)
            value_states = torch.cat([retrieved_value, value_states], dim=2)
            attention_mask = memory_attention_mask(
                attention_mask,
                batch=int(query_states.shape[0]),
                q_len=int(query_states.shape[-2]),
                current_kv_len=current_kv_len,
                memory_len=memory_length,
                device=query_states.device,
            )

        attention_interface = qwen35_mod.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation,
            qwen35_mod.eager_attention_forward,
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    for layer in language_model(model).layers:
        if getattr(layer, "layer_type", None) == "full_attention":
            layer.self_attn._rekv_rotary_emb = language_model(model).rotary_emb
            layer.self_attn._rekv_capture_pre_rope_kv = False
            layer.self_attn._rekv_capture_query_rep = False
            layer.self_attn._rekv_query_rep = None
            layer.self_attn.forward = MethodType(attention_forward, layer.self_attn)
    model._rekv_retrieved_kv_attention = True
    model._rekv_version = REKV_VERSION


def _selected_ids_by_layer(by_layer: Dict[int, List[Any]]) -> Dict[str, List[int]]:
    return {str(layer_idx): [int(block.block_id) for block in blocks] for layer_idx, blocks in by_layer.items()}


def apply_qwen_patches(module: Any) -> None:
    """Patch a loaded ``infer_qwen35_direct`` style module in place."""
    if getattr(module, "_rekv_patches_applied", False):
        return
    module.enable_qwen35_retrieved_kv_attention = functools.partial(
        _enable_qwen35_retrieved_kv_attention_masked, module
    )

    # Qwen3_5TextModel.forward derives position_ids, and create_causal_mask derives
    # q_offset, from get_seq_length(), while get_mask_sizes() uses the absolute
    # seen_tokens. Once the bounded full-attention cache is trimmed (> local_tokens),
    # the trimmed length would make positions stall and mask whole query rows.
    # Returning the absolute count keeps positions, q_offset and kv_offset consistent.
    def get_seq_length(self: Any, layer_idx: Optional[int] = 0) -> int:
        return int(self.seen_tokens)

    module.Qwen35ReKVStreamingCache.get_seq_length = get_seq_length

    memory_cls = module.Qwen35HybridKVMemory
    original_init = memory_cls.__init__
    original_retrieve = memory_cls.retrieve_hybrid

    @functools.wraps(original_init)
    def init(self: Any, processor: Any, model: Any, args: Any) -> None:
        original_init(self, processor, model, args)
        if getattr(args, "prompt_layout", "chat_template_continuation") == "chat_template_continuation":
            prefix, suffix = chat_template_split(processor.tokenizer)
            self.init_prompt_text = prefix
            self.chat_template_suffix = suffix
        else:
            self.chat_template_suffix = None

    @functools.wraps(original_retrieve)
    def retrieve_hybrid(self: Any, question: str, video_topk: int, subtitle_topk: int) -> Any:
        video_by_layer, subtitle_by_layer, debug = original_retrieve(self, question, video_topk, subtitle_topk)
        debug["per_layer_selected_video_ids"] = _selected_ids_by_layer(video_by_layer)
        debug["per_layer_selected_subtitle_ids"] = _selected_ids_by_layer(subtitle_by_layer)
        debug["subtitle_pair_retrieval"] = bool(getattr(self.args, "hybrid_subtitle_pair_retrieval", True))
        debug["rekv_version"] = REKV_VERSION
        return video_by_layer, subtitle_by_layer, debug

    memory_cls.__init__ = init
    memory_cls.retrieve_hybrid = retrieve_hybrid
    module._rekv_patches_applied = True


def build_answer_prompt(
    *,
    layout: str,
    memory: Any,
    processor: Any,
    system_text: str,
    user_text: str,
    new_chat_builder: Any,
) -> str:
    """Prompt text that follows the retrieved memory for each layout."""
    if layout == "chat_template_continuation":
        suffix = getattr(memory, "chat_template_suffix", None)
        if not suffix:
            raise RuntimeError("chat_template_continuation requires memory.chat_template_suffix")
        return f"\n{user_text}{suffix}"
    if layout == "new_chat":
        return new_chat_builder(processor, system_text, user_text)
    if layout == "plain_continuation":
        return f"\n{user_text}<|im_end|>\n<|im_start|>assistant\nAnswer: "
    raise ValueError(f"Unknown prompt layout: {layout}")
