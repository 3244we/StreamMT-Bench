"""Gemma4 ReKV hybrid-KV memory (same design as the Qwen3.5/3.8 runner).

Follows ``Qwen35HybridKVMemory`` (rekv_fair/
infer_qwen35_direct_timed.py) on Gemma4's 8 full-attention layers:

- video/audio blocks are streamed through the language model with a bounded
  cache; the pre-RoPE K/V of every full-attention layer is kept per block;
- each block is represented by its mean key, the question by its mean query,
  and every full-attention layer selects its own top-k blocks (no recency term);
- at answer time the init prompt KV plus the selected block KV are injected
  into the full-attention layers only, and the sliding-window layers start
  from an empty cache, as the Qwen runner does for its linear-attention layers;
- the retrieved-KV attention mask is built explicitly (see rekv_common).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from types import MethodType
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

import rekv_common


@dataclass
class GemmaKVBlock:
    block_id: int
    kind: str
    start: float
    end: float
    length: int
    modalities: List[Dict[str, int]]
    has_audio: bool
    kv_slices: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    key_reps: Dict[int, torch.Tensor]
    retrieval_text: str


def text_model(model: Any) -> Any:
    return model.model.language_model


def text_config(model: Any) -> Any:
    return text_model(model).config


class GemmaBoundedCache:
    """Per-layer KV cache with ReKV-style bounds.

    Full-attention layers keep the last ``local_tokens`` keys (ReKV ``n_local``),
    sliding layers keep the last ``sliding_window`` keys. ``update`` returns the
    untrimmed concatenation so the current step attends to everything it should;
    masks are built by ``build_masks`` from the lengths recorded before a call.
    """

    is_compileable = False

    def __init__(self, layer_types: Sequence[str], local_tokens: int, sliding_window: int) -> None:
        self.layer_types = list(layer_types)
        self.keys: List[Optional[torch.Tensor]] = [None] * len(self.layer_types)
        self.values: List[Optional[torch.Tensor]] = [None] * len(self.layer_types)
        self.limits = [
            int(local_tokens) if layer_type == "full_attention" else int(sliding_window)
            for layer_type in self.layer_types
        ]
        self.full_ref = self.layer_types.index("full_attention")
        self.sliding_ref = self.layer_types.index("sliding_attention") if "sliding_attention" in self.layer_types else None
        self.seen_tokens = 0

    def __len__(self) -> int:
        return len(self.layer_types)

    def length(self, layer_idx: int) -> int:
        cache = self.keys[layer_idx]
        return 0 if cache is None else int(cache.shape[-2])

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        return self.length(self.full_ref if layer_idx is None else int(layer_idx))

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args: Any, **kwargs: Any):
        if self.keys[layer_idx] is None:
            keys, values = key_states, value_states
        else:
            keys = torch.cat([self.keys[layer_idx], key_states], dim=2)
            values = torch.cat([self.values[layer_idx], value_states], dim=2)
        limit = self.limits[layer_idx]
        self.keys[layer_idx] = keys[:, :, -limit:, :].contiguous() if keys.shape[-2] > limit else keys
        self.values[layer_idx] = values[:, :, -limit:, :].contiguous() if values.shape[-2] > limit else values
        return keys, values


def build_masks(
    cache: Optional[GemmaBoundedCache],
    *,
    start: int,
    q_len: int,
    sliding_window: int,
    device: torch.device,
    attn_implementation: str,
    image_groups: Optional[torch.Tensor] = None,
) -> Dict[str, Optional[torch.Tensor]]:
    """Explicit causal / sliding masks for ``[cached keys | new keys]``.

    Cached keys are the most recent positions before ``start``. A single query
    over a full-attention cache needs no mask. ``image_groups`` (one id per new
    token, -1 for non-image tokens) makes tokens of the same image attend to each
    other bidirectionally, as Gemma4 does natively (use_bidirectional_attention=
    "vision": window AND (causal OR same image)).
    """

    def one(past: int, window: Optional[int]) -> Optional[torch.Tensor]:
        q_pos = torch.arange(start, start + q_len, device=device)[:, None]
        k_pos = torch.arange(start - past, start + q_len, device=device)[None, :]
        visible = k_pos <= q_pos
        if image_groups is not None:
            groups = image_groups.to(device)
            same = (groups[:, None] == groups[None, :]) & (groups[:, None] >= 0)
            visible[:, past:] = visible[:, past:] | same
        if window is not None:
            visible = visible & (q_pos - k_pos < window)
        if q_len == 1 and bool(visible.all()):
            return None
        mask = visible[None, None]
        if attn_implementation == "sdpa":
            return mask
        additive = torch.zeros(mask.shape, dtype=torch.float32, device=device)
        return additive.masked_fill(~mask, torch.finfo(torch.float32).min)

    full_past = 0 if cache is None else cache.length(cache.full_ref)
    sliding_past = 0 if cache is None or cache.sliding_ref is None else cache.length(cache.sliding_ref)
    return {
        "full_attention": one(full_past, None),
        "sliding_attention": one(sliding_past, int(sliding_window)),
    }


def enable_gemma4_retrieved_kv_attention(model: Any) -> None:
    """Patch Gemma4 full-attention layers to capture q/k and read retrieved KV."""
    if getattr(model, "_rekv_retrieved_kv_attention", False):
        return
    from transformers.models.gemma4 import modeling_gemma4 as gemma4_mod

    lm = text_model(model)

    def rope(attn: Any, tensor: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        cos, sin = attn._rekv_rotary_emb(tensor, positions.to(tensor.device), "full_attention")
        cos = cos.to(device=tensor.device, dtype=tensor.dtype)
        sin = sin.to(device=tensor.device, dtype=tensor.dtype)
        return gemma4_mod.apply_rotary_pos_emb(tensor, cos, sin, unsqueeze_dim=1)

    def attention_forward(
        self: Any,
        hidden_states: torch.Tensor,
        position_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        shared_kv_states: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        past_key_values: Any = None,
        retrieved_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings
        memory = retrieved_kv.get(self.layer_idx) if retrieved_kv is not None else None
        if memory is not None:
            # As in the Qwen runner: each layer places the prompt right after its own
            # retrieved memory (lengths can differ across layers).
            past = past_key_values.length(self.layer_idx) if past_key_values is not None else 0
            positions = torch.arange(
                int(memory[0].shape[-2]) + past,
                int(memory[0].shape[-2]) + past + int(input_shape[-1]),
                dtype=torch.long,
                device=hidden_states.device,
            )[None, :]
            cos, sin = self._rekv_rotary_emb(hidden_states, positions, "full_attention")

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))
        if getattr(self, "_rekv_capture_query_rep", False):
            skip = int(getattr(self, "_rekv_query_skip_tokens", 0))
            rep_source = query_states[:, skip:] if query_states.shape[1] > skip else query_states
            self._rekv_query_rep = rep_source.detach().float().mean(dim=1).reshape(query_states.shape[0], -1).cpu()
        query_states = gemma4_mod.apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2).transpose(1, 2)

        key_raw = self.k_proj(hidden_states).view(hidden_shape)
        value_raw = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_raw
        key_states = self.k_norm(key_raw)
        value_states = self.v_norm(value_raw).transpose(1, 2)
        if getattr(self, "_rekv_capture_pre_rope_kv", False):
            self._rekv_pre_rope_kv = (key_states.transpose(1, 2).detach(), value_states.detach())
        key_states = gemma4_mod.apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2).transpose(1, 2)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        if memory is not None:
            retrieved_key, retrieved_value = memory
            memory_length = int(retrieved_key.shape[-2])
            retrieved_key = retrieved_key.to(device=key_states.device, dtype=key_states.dtype)
            retrieved_value = retrieved_value.to(device=value_states.device, dtype=value_states.dtype)
            if retrieved_key.shape[0] != key_states.shape[0]:
                retrieved_key = retrieved_key.expand(key_states.shape[0], -1, -1, -1)
                retrieved_value = retrieved_value.expand(value_states.shape[0], -1, -1, -1)
            memory_positions = torch.arange(memory_length, dtype=torch.long, device=key_states.device)[None, :]
            retrieved_key = rope(self, retrieved_key, memory_positions)
            current_kv_len = int(key_states.shape[-2])
            key_states = torch.cat([retrieved_key, key_states], dim=2)
            value_states = torch.cat([retrieved_value, value_states], dim=2)
            attention_mask = rekv_common.memory_attention_mask(
                attention_mask,
                batch=int(query_states.shape[0]),
                q_len=int(query_states.shape[-2]),
                current_kv_len=current_kv_len,
                memory_len=memory_length,
                device=query_states.device,
            )

        attention_interface = gemma4_mod.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, gemma4_mod.eager_attention_forward
        )
        kwargs.pop("position_ids", None)
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0,
            scaling=self.scaling,
            sliding_window=None,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    for layer in lm.layers:
        attn = layer.self_attn
        if attn.layer_type == "full_attention":
            if attn.is_kv_shared_layer:
                raise RuntimeError("Gemma4 KV-shared full-attention layers are not supported by this runner.")
            attn._rekv_rotary_emb = lm.rotary_emb
            attn._rekv_capture_pre_rope_kv = False
            attn._rekv_capture_query_rep = False
            attn._rekv_query_rep = None
            attn.forward = MethodType(attention_forward, attn)
    model._rekv_retrieved_kv_attention = True
    model._rekv_version = rekv_common.REKV_VERSION


def block_key_rep(attn: Any, key: torch.Tensor) -> torch.Tensor:
    """Mean pre-RoPE key over tokens, repeated to query heads (as in the Qwen runner)."""
    num_heads = int(attn.config.num_attention_heads)
    batch, kv_heads, length, head_dim = key.shape
    expanded = key.detach().float()
    if kv_heads != num_heads and num_heads % kv_heads == 0:
        groups = num_heads // kv_heads
        expanded = (
            expanded.view(batch, kv_heads, 1, length, head_dim)
            .expand(batch, kv_heads, groups, length, head_dim)
            .reshape(batch, num_heads, length, head_dim)
        )
    return expanded.mean(dim=2).reshape(batch, -1).cpu()


def select_rekv_blocks(scored: Sequence[Tuple[float, GemmaKVBlock]], topk: int, chunk_size: int) -> List[GemmaKVBlock]:
    """Same chunked top-k as ``Qwen35ReplayMemory.select_rekv_blocks``."""
    if topk <= 0 or not scored:
        return []
    ordered = sorted(scored, key=lambda item: item[1].block_id)
    if len(ordered) <= topk:
        return [block for _, block in ordered]
    chunk_size = max(1, int(chunk_size))
    if topk % chunk_size != 0:
        chunk_size = 1
    chunks = []
    for start in range(0, len(ordered), chunk_size):
        chunk = ordered[start : start + chunk_size]
        chunks.append((sum(item[0] for item in chunk) / max(1, len(chunk)), start, chunk))
    selected_chunks = sorted(chunks, key=lambda item: item[0], reverse=True)[: max(1, topk // chunk_size)]
    selected = [item for _, _, chunk in selected_chunks for item in chunk]
    selected.sort(key=lambda item: item[1].block_id)
    return [block for _, block in selected[:topk]]


class Gemma4HybridKVMemory:
    """Gemma4 counterpart of ``Qwen35HybridKVMemory`` (video/audio blocks only)."""

    def __init__(self, *, adapter: Any, processor: Any, model: Any, args: Any, encode_audio: Any) -> None:
        enable_gemma4_retrieved_kv_attention(model)
        self.adapter = adapter
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.model = model
        self.args = args
        self.encode_audio = encode_audio
        self.lm = text_model(model)
        self.config = text_config(model)
        self.attn_implementation = str(self.config._attn_implementation)
        self.device = self.lm.embed_tokens.weight.device
        self.dtype = self.lm.embed_tokens.weight.dtype
        self.full_attention_layers = [
            idx for idx, layer_type in enumerate(self.config.layer_types) if layer_type == "full_attention"
        ]
        self.sliding_window = int(self.config.sliding_window)
        self.local_tokens = max(1, int(args.replay_local_tokens))
        self.cache = self._new_cache()
        self.position = 0
        self.blocks: List[GemmaKVBlock] = []
        self.init_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
        self.init_length = 0
        self.video_total_length = 0
        self.audio_failures = 0
        prefix, suffix = rekv_common.chat_template_split(self.tokenizer)
        self.init_prompt_text = prefix
        self.chat_template_suffix = suffix
        self.token_ids = {
            name: int(getattr(model.config, attr))
            for name, attr in (
                ("boi", "boi_token_id"),
                ("eoi", "eoi_token_id"),
                ("boa", "boa_token_id"),
                ("eoa", "eoa_token_index"),
            )
            if getattr(model.config, attr, None) is not None
        }

    def _new_cache(self) -> GemmaBoundedCache:
        return GemmaBoundedCache(self.config.layer_types, self.local_tokens, self.sliding_window)

    def text_embeds(self, token_ids: Sequence[int]) -> torch.Tensor:
        ids = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            return self.lm.embed_tokens(ids)[0]

    def _forward(
        self,
        embeddings: torch.Tensor,
        cache: Optional[GemmaBoundedCache],
        start: int,
        retrieved_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        image_groups: Optional[torch.Tensor] = None,
    ) -> Any:
        q_len = int(embeddings.shape[0])
        masks = build_masks(
            cache,
            start=start,
            q_len=q_len,
            sliding_window=self.sliding_window,
            device=self.device,
            attn_implementation=self.attn_implementation,
            image_groups=image_groups,
        )
        position_ids = torch.arange(start, start + q_len, dtype=torch.long, device=self.device)[None, :]
        with torch.inference_mode():
            return self.lm(
                inputs_embeds=embeddings.to(device=self.device, dtype=self.dtype).unsqueeze(0),
                attention_mask=masks,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=cache is not None,
                retrieved_kv=retrieved_kv,
            )

    def _stream(
        self, embeddings: torch.Tensor, image_groups: Optional[torch.Tensor] = None
    ) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        modules = [self.lm.layers[idx].self_attn for idx in self.full_attention_layers]
        for attn in modules:
            attn._rekv_capture_pre_rope_kv = True
            attn._rekv_pre_rope_kv = None
        try:
            self._forward(embeddings, self.cache, self.position, image_groups=image_groups)
        finally:
            for attn in modules:
                attn._rekv_capture_pre_rope_kv = False
        self.position += int(embeddings.shape[0])
        captured: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for idx, attn in zip(self.full_attention_layers, modules):
            key, value = attn._rekv_pre_rope_kv
            captured[idx] = (key.to("cpu"), value.to("cpu"))
            attn._rekv_pre_rope_kv = None
        return captured

    def _ensure_init(self) -> None:
        if self.init_kv is not None:
            return
        ids = self.tokenizer(self.init_prompt_text, add_special_tokens=False).input_ids
        self.init_kv = self._stream(self.text_embeds(ids))
        self.init_length = len(ids)

    def _block_embeddings(
        self, visual: torch.Tensor, audio: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, List[Dict[str, int]], torch.Tensor]:
        """Block embeddings, modality spans, and a 0/-1 mask of image soft tokens."""
        parts: List[torch.Tensor] = []
        image_flags: List[int] = []
        modalities: List[Dict[str, int]] = []

        def wrap(open_name: str, close_name: str, soft: torch.Tensor, modality: str) -> None:
            if open_name in self.token_ids:
                parts.append(self.text_embeds([self.token_ids[open_name]]))
                image_flags.append(-1)
            parts.append(soft.to(device=self.device, dtype=self.dtype))
            image_flags.extend([0 if modality == "video" else -1] * int(soft.shape[0]))
            if close_name in self.token_ids:
                parts.append(self.text_embeds([self.token_ids[close_name]]))
                image_flags.append(-1)
            modalities.append({"modality": modality, "length": int(soft.shape[0])})

        wrap("boi", "eoi", visual, "video")
        if audio is not None and audio.numel() > 0:
            wrap("boa", "eoa", audio, "audio")
        return torch.cat(parts, dim=0), modalities, torch.tensor(image_flags, dtype=torch.long)

    def add_blocks(
        self,
        visuals: Sequence[torch.Tensor],
        audios: Sequence[Optional[torch.Tensor]],
        timestamps: Sequence[float],
    ) -> int:
        """Stream a batch of encoded frames (with their audio) into the KV memory."""
        if not visuals:
            return 0
        self._ensure_init()
        block_embeds: List[torch.Tensor] = []
        block_modalities: List[List[Dict[str, int]]] = []
        group_parts: List[torch.Tensor] = []
        for visual, audio in zip(visuals, audios):
            embeds, modalities, image_flags = self._block_embeddings(visual, audio)
            block_embeds.append(embeds)
            block_modalities.append(modalities)
            # Unique id per image so only tokens of the same frame are bidirectional.
            group_parts.append(torch.where(image_flags >= 0, len(self.blocks) + len(group_parts), -1))
        captured = self._stream(torch.cat(block_embeds, dim=0), image_groups=torch.cat(group_parts))
        offset = 0
        for embeds, modalities, audio, timestamp in zip(block_embeds, block_modalities, audios, timestamps):
            length = int(embeds.shape[0])
            kv_slices: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            key_reps: Dict[int, torch.Tensor] = {}
            for idx, (key, value) in captured.items():
                key_slice = key[:, :, offset : offset + length, :].contiguous()
                value_slice = value[:, :, offset : offset + length, :].contiguous()
                kv_slices[idx] = (key_slice, value_slice)
                key_reps[idx] = block_key_rep(self.lm.layers[idx].self_attn, key_slice)[0]
            self.blocks.append(
                GemmaKVBlock(
                    block_id=len(self.blocks),
                    kind="video",
                    start=float(timestamp),
                    end=float(timestamp),
                    length=length,
                    modalities=modalities,
                    has_audio=audio is not None and audio.numel() > 0,
                    kv_slices=kv_slices,
                    key_reps=key_reps,
                    retrieval_text=f"video/audio memory at {float(timestamp):.2f}s",
                )
            )
            self.video_total_length += length
            offset += length
        return len(block_embeds)

    def capture_query_reps(self, question: str) -> Dict[int, torch.Tensor]:
        # Gemma's tokenizer adds no <bos>; prepend it so activations match the
        # stream (which starts with <bos>), and leave it out of the mean query.
        ids = self.tokenizer(question, add_special_tokens=False).input_ids
        bos = getattr(self.tokenizer, "bos_token_id", None)
        skip = 0
        if bos is not None:
            ids = [int(bos)] + ids
            skip = 1
        modules = [self.lm.layers[idx].self_attn for idx in self.full_attention_layers]
        for attn in modules:
            attn._rekv_capture_query_rep = True
            attn._rekv_query_skip_tokens = skip
            attn._rekv_query_rep = None
        try:
            self._forward(self.text_embeds(ids), None, 0)
        finally:
            for attn in modules:
                attn._rekv_capture_query_rep = False
        return {
            idx: attn._rekv_query_rep[0].detach().cpu()
            for idx, attn in zip(self.full_attention_layers, modules)
            if attn._rekv_query_rep is not None
        }

    def retrieve(self, question: str, topk: int, chunk_size: int) -> Tuple[Dict[int, List[GemmaKVBlock]], Dict[str, Any]]:
        by_layer: Dict[int, List[GemmaKVBlock]] = {idx: [] for idx in self.full_attention_layers}
        if self.blocks and topk > 0:
            query_reps = self.capture_query_reps(question)
            for idx in self.full_attention_layers:
                q_vec = query_reps[idx].float().flatten()
                scored = [(float(torch.dot(q_vec, block.key_reps[idx].float().flatten())), block) for block in self.blocks]
                by_layer[idx] = select_rekv_blocks(scored, topk, chunk_size)
        anchor = by_layer[self.full_attention_layers[0]] if self.full_attention_layers else []
        debug = {
            "retrieval_mode": "rekv_query_key_topk",
            "rekv_version": rekv_common.REKV_VERSION,
            "selected": [
                {
                    "id": block.block_id,
                    "kind": block.kind,
                    "start": block.start,
                    "end": block.end,
                    "length": block.length,
                    "modalities": block.modalities,
                    "has_audio": block.has_audio,
                    "text": block.retrieval_text,
                }
                for block in sorted(anchor, key=lambda block: (block.start, block.block_id))
            ],
            "selected_note": "selected lists the first full-attention layer; see per_layer_selected_video_ids",
            "per_layer_selected_video_ids": {
                str(idx): [block.block_id for block in blocks] for idx, blocks in by_layer.items()
            },
            "num_blocks_total": len(self.blocks),
            "num_video_blocks_total": len(self.blocks),
            "num_selected": len(anchor),
            "num_selected_video": len(anchor),
            "num_selected_with_audio": sum(1 for block in anchor if block.has_audio),
            "target_retrieve_blocks": int(topk),
            "visual_block_tokens": int(self.args.visual_block_tokens),
            "audio_tokens_per_block": int(self.args.audio_tokens_per_block),
            "retrieve_chunk_size": int(chunk_size),
        }
        return by_layer, debug

    def build_retrieved_kv(self, by_layer: Dict[int, List[GemmaKVBlock]]) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Dict[int, int]]:
        retrieved: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        lengths: Dict[int, int] = {}
        for idx in self.full_attention_layers:
            keys: List[torch.Tensor] = []
            values: List[torch.Tensor] = []
            if self.init_kv is not None:
                keys.append(self.init_kv[idx][0])
                values.append(self.init_kv[idx][1])
            for block in sorted(by_layer.get(idx, []), key=lambda block: (block.start, block.block_id)):
                keys.append(block.kv_slices[idx][0])
                values.append(block.kv_slices[idx][1])
            if not keys:
                continue
            key = torch.cat(keys, dim=2).to(self.device)
            value = torch.cat(values, dim=2).to(self.device)
            retrieved[idx] = (key, value)
            lengths[idx] = int(key.shape[-2])
        return retrieved, lengths

    def stop_token_ids(self) -> set[int]:
        stop: set[int] = set()
        for source in (
            getattr(getattr(self.model, "generation_config", None), "eos_token_id", None),
            getattr(self.model.config, "eos_token_id", None),
            getattr(self.config, "eos_token_id", None),
            getattr(self.tokenizer, "eos_token_id", None),
        ):
            if source is None:
                continue
            for token_id in source if isinstance(source, (list, tuple, set)) else (source,):
                if token_id is not None:
                    stop.add(int(token_id))
        for token in ("<turn|>", "<end_of_turn>"):
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            if isinstance(token_id, int) and token_id != getattr(self.tokenizer, "unk_token_id", None):
                stop.add(token_id)
        return stop

    @torch.inference_mode()
    def generate(
        self,
        *,
        question: str,
        history_text: str,
        target_time: Optional[float],
        retrieval_query: Optional[str],
        max_new_tokens: int,
        temperature: float,
        top_p: Optional[float],
    ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        if temperature and temperature > 0:
            raise ValueError("The Gemma4 hybrid-KV runner decodes greedily, as the Qwen runner does.")
        started = time.time()
        self._ensure_init()
        effective_query = retrieval_query or question
        by_layer, debug = self.retrieve(
            effective_query,
            topk=max(0, int(self.args.retrieve_memory_blocks)),
            chunk_size=max(1, int(self.args.retrieve_chunk_size)),
        )
        retrieved_kv, memory_lengths = self.build_retrieved_kv(by_layer)
        memory_length = max(memory_lengths.values()) if memory_lengths else 0

        user_parts: List[str] = []
        if history_text:
            user_parts.append(history_text.strip())
        user_parts.append(f"Question: {question}")
        user_parts.append("Give the specific answer, not a broad scene description.")
        user_text = "\n\n".join(user_parts)
        prompt = f"\n{user_text}{self.chat_template_suffix}"
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids

        cache = self._new_cache()
        position = memory_length
        outputs = self._forward(self.text_embeds(prompt_ids), cache, position, retrieved_kv)
        position += len(prompt_ids)
        logits = self.model.lm_head(outputs.last_hidden_state[:, -1:, :])

        stop_ids = self.stop_token_ids()
        output_ids: List[int] = []
        first_token_sec: Optional[float] = None
        for _ in range(max_new_tokens):
            token = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            if token in stop_ids:
                break
            if first_token_sec is None:
                first_token_sec = time.time() - started
            output_ids.append(token)
            if len(output_ids) >= max_new_tokens:
                break
            outputs = self._forward(self.text_embeds([token]), cache, position, retrieved_kv)
            position += 1
            logits = self.model.lm_head(outputs.last_hidden_state[:, -1:, :])

        raw = self.tokenizer.decode(output_ids, skip_special_tokens=False)
        answer = self.adapter._clean_generated_text(
            self.tokenizer.decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        )
        full_generate_sec = time.time() - started
        debug.update(
            {
                "retrieval_query_includes_managed_context": bool(retrieval_query),
                "retrieval_query_chars": len(effective_query),
                "prompt_mode": "original_rekv",
                "prompt_layout": "chat_template_continuation",
                "prompt_uses_chat_template": True,
                "retrieved_memory_tokens": memory_length,
                "retrieved_memory_tokens_by_layer": {str(k): v for k, v in memory_lengths.items()},
                "init_tokens": self.init_length,
                "offline_memory_tokens_total": self.video_total_length,
                "text_prompt_tokens": len(prompt_ids),
                "input_memory_tokens": memory_length,
                "input_total_context_tokens": memory_length + len(prompt_ids),
                "num_generated_tokens": len(output_ids),
                "raw_generation": raw[:4000],
                "first_token_sec": first_token_sec,
                "full_generate_sec": full_generate_sec,
            }
        )
        timing = {
            "first_token_sec": first_token_sec,
            "full_generate_sec": full_generate_sec,
            "text_token_count": len(prompt_ids),
            "memory_token_count": memory_length,
            "total_context_tokens": memory_length + len(prompt_ids),
            "num_generated_tokens": len(output_ids),
        }
        return answer, debug, timing
