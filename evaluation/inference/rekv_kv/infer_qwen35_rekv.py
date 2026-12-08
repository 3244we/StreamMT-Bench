#!/usr/bin/env python3
"""Direct Qwen3.5-VL multi-turn baseline for the ReKV dialogue runner.

Built on rekv_fair/infer_qwen35_direct_timed.py, with the retrieved-KV
attention mask, per-layer retrieval and the chat-template continuation prompt
from rekv_common.py.

This runner keeps the same dataset/video/subtitle conventions as
infer_multiturn_dialogues.py, but uses Qwen3.5-VL through the native
Transformers processor instead of ReKV's LLaVA-OneVision KV-cache path.
Each turn sees only the video prefix up to the turn timestamp plus the
subtitle prefix for the same time range.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
import re
from types import MethodType
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from decord import VideoReader, cpu
from PIL import Image
from transformers.cache_utils import DynamicCache
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor, logging as hf_logging

SCRIPT_DIR = Path(__file__).resolve().parent
REKV_ROOT = Path(os.environ.get("STREAMMT_REKV_ROOT", SCRIPT_DIR.parent / "rekv"))
sys.path.insert(0, str(REKV_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

import rekv_common  # noqa: E402

from multiturn_dialogue_inference.infer_multiturn_dialogues import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PRECOMPUTED_ASR_DIR,
    Turn,
    avg_generation_time,
    build_run_dir,
    configure_cache,
    format_subtitle_window,
    jsonable_args,
    load_completed,
    load_json,
    load_precomputed_subtitle_segments,
    load_video_map,
    normalize_turns,
    resolve_video_path,
    row_id,
    safe_float,
    should_keep_row,
    timestamp_to_sampled_frame,
    write_json,
)

DEFAULT_QWEN35_MODEL = "Qwen/Qwen3.5-9B"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run direct Qwen3.5-VL on multi-turn dialogue data.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, default=None)
    parser.add_argument("--video-map", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_QWEN35_MODEL)
    parser.add_argument("--sample-fps", "--sample_fps", dest="sample_fps", type=float, default=0.5)
    parser.add_argument("--max-video-frames", type=int, default=128)
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=401408)
    parser.add_argument("--subtitle-context-max-chars", type=int, default=20000)
    parser.add_argument("--memory-mode", choices=("prefix", "retrieved", "replay_cache", "hybrid_kv"), default="prefix")
    parser.add_argument("--retrieved-video-frames", type=int, default=32)
    parser.add_argument("--retrieved-subtitle-lines", type=int, default=24)
    parser.add_argument("--replay-max-new-video-blocks-per-turn", type=int, default=0)
    parser.add_argument("--replay-encode-batch-size", type=int, default=8)
    parser.add_argument("--replay-block-tokens", type=int, default=196)
    parser.add_argument("--replay-local-tokens", type=int, default=15000)
    parser.add_argument("--replay-retrieve-video-blocks", type=int, default=24)
    parser.add_argument("--replay-retrieve-subtitle-blocks", type=int, default=12)
    parser.add_argument("--replay-retrieve-chunk-size", type=int, default=1)
    parser.add_argument("--replay-subtitle-block-chars", type=int, default=800)
    parser.add_argument("--no-hybrid-subtitle-pair-retrieval", dest="hybrid_subtitle_pair_retrieval", action="store_false")
    parser.add_argument("--hybrid-subtitle-pair-retrieval", dest="hybrid_subtitle_pair_retrieval", action="store_true")
    parser.set_defaults(hybrid_subtitle_pair_retrieval=False)
    parser.add_argument(
        "--prompt-layout",
        choices=("chat_template_continuation", "new_chat", "plain_continuation"),
        default="chat_template_continuation",
        help="Text that follows the retrieved memory. --hybrid-new-chat-prompt is ignored by this runner.",
    )
    parser.add_argument("--hybrid-paired-video-radius", type=int, default=2)
    parser.add_argument("--hybrid-paired-subtitle-radius", type=int, default=1)
    parser.add_argument(
        "--hybrid-prompt-selected-text",
        action="store_true",
        help="Ablation/debug mode: also paste selected subtitle/video block summaries into the text prompt.",
    )
    parser.add_argument(
        "--hybrid-prompt-memory-hint",
        action="store_true",
        help="Ablation/debug mode: tell the model that retrieved KV memory is injected into attention.",
    )
    parser.add_argument(
        "--hybrid-new-chat-prompt",
        action="store_true",
        help="Ablation/debug mode: start a new chat after retrieved KV instead of continuing the memory user turn.",
    )
    parser.add_argument("--hybrid-prompt-selected-text-chars", type=int, default=3000)
    parser.add_argument("--precomputed-asr-dir", type=Path, default=DEFAULT_PRECOMPUTED_ASR_DIR)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument(
        "--empty-answer-retry",
        choices=("none", "suppress_first_eos", "native_chat_template"),
        default="none",
        help=(
            "Keep the initial greedy decode unchanged. If its first token is EOS, "
            "optionally retry once without changing any successful initial answer."
        ),
    )
    parser.add_argument("--empty-answer-retry-max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--dialogue-context-mode",
        choices=("none", "gt", "self"),
        default=None,
        help=(
            "Controls only prior QA text context. none stores no prior QA turns, "
            "gt uses reference answers, and self uses generated answers. "
            "Video/subtitle KV memory is unaffected."
        ),
    )
    parser.add_argument(
        "--dialogue-context-manager",
        choices=("none", "selective"),
        default="none",
        help=(
            "For gt/self modes, optionally ask the model to select and summarize only prior "
            "dialogue facts relevant to the current question before answering."
        ),
    )
    parser.add_argument("--dialogue-context-manager-max-new-tokens", type=int, default=192)
    parser.add_argument("--dialogue-context-manager-max-chars", type=int, default=1200)
    parser.add_argument(
        "--dialogue-context-manager-use-for-retrieval",
        action="store_true",
        help="Also prepend the managed dialogue context to the ReKV retrieval query.",
    )
    parser.add_argument("--include-history", action="store_true", help="Backward-compatible alias for --dialogue-context-mode self.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--selection-mode", choices=("by_reward", "by_combined"), default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-missing-video", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.dialogue_context_mode is None:
        args.dialogue_context_mode = "self" if args.include_history else "none"
    return args


def model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def language_model(model: Any) -> Any:
    return model.model.language_model


def enable_qwen35_retrieved_kv_attention(model: Any) -> None:
    """Patch full-attention layers so retrieved memory is read only inside attention."""
    if getattr(model, "_rekv_retrieved_kv_attention", False):
        return

    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen35_mod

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
            key_states = torch.cat([retrieved_key, key_states], dim=2)
            value_states = torch.cat([retrieved_value, value_states], dim=2)
            if attention_mask is not None:
                memory_mask = torch.zeros(
                    *attention_mask.shape[:-1],
                    memory_length,
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
                attention_mask = torch.cat([memory_mask, attention_mask], dim=-1)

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


def text_embedding_layer(model: Any) -> Any:
    return language_model(model).embed_tokens


def normalize_vector(tensor: torch.Tensor) -> torch.Tensor:
    vector = tensor.detach().float().mean(dim=0)
    return torch.nn.functional.normalize(vector, p=2, dim=0).cpu()


def repeat_kv_heads(tensor: torch.Tensor, num_heads: int) -> torch.Tensor:
    if tensor.ndim != 4:
        return tensor
    batch, kv_heads, length, head_dim = tensor.shape
    if num_heads <= 0 or num_heads == kv_heads or num_heads % kv_heads != 0:
        return tensor
    groups = num_heads // kv_heads
    return (
        tensor.view(batch, kv_heads, 1, length, head_dim)
        .expand(batch, kv_heads, groups, length, head_dim)
        .reshape(batch, num_heads, length, head_dim)
    )


def full_attention_num_heads(attn: Any, fallback: int) -> int:
    for name in ("num_attention_heads", "num_heads", "n_heads"):
        value = getattr(attn, name, None)
        if value is not None:
            return int(value)
    config = getattr(attn, "config", None)
    value = getattr(config, "num_attention_heads", None)
    if value is not None:
        return int(value)
    groups = getattr(attn, "num_key_value_groups", None)
    if groups is not None and fallback > 0:
        return int(groups) * int(fallback)
    return int(fallback)


def block_key_rep(attn: Any, key: torch.Tensor) -> torch.Tensor:
    num_heads = full_attention_num_heads(attn, int(key.shape[1]) if key.ndim == 4 else 0)
    expanded = repeat_kv_heads(key.detach().float(), num_heads)
    return expanded.mean(dim=2).reshape(expanded.shape[0], -1).cpu()


@dataclass
class ReplayBlock:
    block_id: int
    kind: str
    start: float
    end: float
    embeddings: torch.Tensor
    retrieval_vector: torch.Tensor
    retrieval_text: str


class Qwen35ReplayMemory:
    def __init__(self, processor: Any, model: Any, args: argparse.Namespace) -> None:
        self.processor = processor
        self.model = model
        self.args = args
        self.blocks: List[ReplayBlock] = []

    @property
    def device(self) -> torch.device:
        return model_device(self.model)

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    @property
    def block_tokens(self) -> int:
        return max(1, int(getattr(self.args, "replay_block_tokens", 196)))

    def pad_token_id(self) -> int:
        tokenizer = self.processor.tokenizer
        pad_token_id = tokenizer.eos_token_id
        if pad_token_id is None:
            pad_token_id = tokenizer.pad_token_id
        return int(pad_token_id if pad_token_id is not None else 0)

    def token_ids_to_embeds(self, token_ids: Sequence[int]) -> torch.Tensor:
        ids = torch.as_tensor([list(token_ids)], dtype=torch.long, device=self.device)
        return text_embedding_layer(self.model)(ids)[0].detach()

    def text_embeds(self, text: str) -> torch.Tensor:
        token_ids = self.processor.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
        token_ids = token_ids.to(self.device)
        embeds = text_embedding_layer(self.model)(token_ids)[0]
        return embeds.detach()

    def fixed_text_block_items(self, text: str) -> List[Tuple[torch.Tensor, str]]:
        tokenizer = self.processor.tokenizer
        token_ids = tokenizer(text, add_special_tokens=False).input_ids
        if not token_ids:
            return []
        block_size = self.block_tokens
        pad_token_id = self.pad_token_id()
        items: List[Tuple[torch.Tensor, str]] = []
        for start in range(0, len(token_ids), block_size):
            raw_chunk = list(token_ids[start : start + block_size])
            block_text = tokenizer.decode(
                raw_chunk,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip()
            chunk = list(raw_chunk)
            if len(chunk) < block_size:
                chunk.extend([pad_token_id] * (block_size - len(chunk)))
            items.append((self.token_ids_to_embeds(chunk), block_text))
        return items

    def fixed_text_blocks(self, text: str) -> List[torch.Tensor]:
        return [embeds for embeds, _ in self.fixed_text_block_items(text)]

    def resize_video_block(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Match ReKV's one-frame, fixed-token video block contract."""
        embeddings = embeddings.detach()
        block_size = self.block_tokens
        length = int(embeddings.shape[0])
        if length == block_size:
            return embeddings
        if length > block_size:
            pooled = torch.nn.functional.adaptive_avg_pool1d(
                embeddings.T.unsqueeze(0).float(),
                block_size,
            )[0].T
            return pooled.to(device=embeddings.device, dtype=embeddings.dtype)
        pad = self.token_ids_to_embeds([self.pad_token_id()]).to(device=embeddings.device, dtype=embeddings.dtype)
        return torch.cat([embeddings, pad.expand(block_size - length, -1)], dim=0)

    def select_rekv_blocks(
        self,
        scored_blocks: Sequence[Tuple[float, Any]],
        topk: int,
        chunk_size: int,
    ) -> List[Any]:
        if topk <= 0 or not scored_blocks:
            return []
        ordered = sorted(scored_blocks, key=lambda item: item[1].block_id)
        if len(ordered) <= topk:
            return [block for _, block in ordered]
        chunk_size = max(1, int(chunk_size))
        if topk % chunk_size != 0:
            chunk_size = 1
        chunks = []
        for start in range(0, len(ordered), chunk_size):
            chunk = ordered[start : start + chunk_size]
            score = sum(item[0] for item in chunk) / max(1, len(chunk))
            chunks.append((score, start, chunk))
        selected_chunks = sorted(chunks, key=lambda item: item[0], reverse=True)[: max(1, topk // chunk_size)]
        selected = [item for _, _, chunk in selected_chunks for item in chunk]
        selected.sort(key=lambda item: item[1].block_id)
        return [block for _, block in selected[:topk]]

    def add_text_block(self, text: str, start: float, end: float) -> int:
        text = str(text or "").strip()
        if not text:
            return 0
        payload = f"[Transcript {start:.2f}s-{end:.2f}s]\n{text}\n"
        added = 0
        for embeds, block_text in self.fixed_text_block_items(payload):
            self.blocks.append(
                ReplayBlock(
                    block_id=len(self.blocks),
                    kind="subtitle",
                    start=float(start),
                    end=float(end),
                    embeddings=embeds.to("cpu"),
                    retrieval_vector=normalize_vector(embeds),
                    retrieval_text=block_text or text[:500],
                )
            )
            added += 1
        return added

    def add_video_block(self, frame: Image.Image, timestamp: float) -> None:
        self.add_video_blocks([frame], [timestamp])

    def add_video_blocks(self, frames: Sequence[Image.Image], timestamps: Sequence[float]) -> None:
        if not frames:
            return
        base_image_processor = getattr(self.processor, "image_processor", self.processor)
        processed_frames = list(frames)
        if self.args.max_pixels and self.args.max_pixels > 0:
            processed_frames = []
            for frame in frames:
                pixels = max(1, frame.width * frame.height)
                scale = min(1.0, math.sqrt(float(self.args.max_pixels) / float(pixels)))
                if scale < 1.0:
                    new_size = (max(1, int(frame.width * scale)), max(1, int(frame.height * scale)))
                    processed_frames.append(frame.resize(new_size, Image.Resampling.BICUBIC))
                else:
                    processed_frames.append(frame)
        image_kwargs: Dict[str, Any] = {}
        if self.args.min_pixels and self.args.min_pixels > 0:
            image_kwargs["min_pixels"] = int(self.args.min_pixels)
        if self.args.max_pixels and self.args.max_pixels > 0:
            image_kwargs["max_pixels"] = int(self.args.max_pixels)
        try:
            processed = base_image_processor(images=processed_frames, return_tensors="pt", **image_kwargs)
        except TypeError:
            processed = base_image_processor(images=processed_frames, return_tensors="pt")
        pixel_values = processed["pixel_values"].to(device=self.device, dtype=self.dtype)
        image_grid_thw = processed.get("image_grid_thw")
        image_grid_thw = image_grid_thw.to(self.device) if image_grid_thw is not None else None
        with torch.no_grad():
            if hasattr(self.model.model, "get_image_features"):
                image_outputs = self.model.model.get_image_features(
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    return_dict=True,
                )
                visuals = list(image_outputs.pooler_output)
            else:
                visual_model = getattr(self.model.model, "visual")
                visual_embeddings = visual_model(pixel_values, grid_thw=image_grid_thw)
                if image_grid_thw is None:
                    base = max(1, visual_embeddings.shape[0] // len(frames))
                    counts = [base] * len(frames)
                    counts[-1] += visual_embeddings.shape[0] - sum(counts)
                else:
                    merge_size = int(getattr(visual_model, "spatial_merge_size", 2))
                    counts = (image_grid_thw.prod(-1) // (merge_size**2)).tolist()
                offset = 0
                visuals = []
                for count in counts:
                    visuals.append(visual_embeddings[offset : offset + count])
                    offset += count
        for visual, timestamp in zip(visuals, timestamps):
            embeds = self.resize_video_block(visual.detach())
            self.blocks.append(
                ReplayBlock(
                    block_id=len(self.blocks),
                    kind="video",
                    start=float(timestamp),
                    end=float(timestamp),
                    embeddings=embeds.to("cpu"),
                    retrieval_vector=normalize_vector(embeds),
                    retrieval_text=f"video frame at {timestamp:.2f}s",
                )
            )

    def add_segment(
        self,
        video_path: Path,
        subtitle_segments: Sequence[Dict[str, Any]],
        start_time: float,
        end_time: float,
    ) -> Dict[str, Any]:
        if end_time <= start_time:
            return {"video_blocks": 0, "subtitle_blocks": 0}

        subtitle_blocks = 0
        current_text: List[str] = []
        current_start: Optional[float] = None
        current_end = start_time
        for seg in subtitle_segments:
            seg_start = safe_float(seg.get("start"))
            seg_end = safe_float(seg.get("end"))
            text = str(seg.get("text") or "").strip()
            if seg_start is None or seg_end is None or not text:
                continue
            if seg_end <= start_time or seg_start > end_time:
                continue
            if current_start is None:
                current_start = seg_start
            candidate = (" ".join(current_text + [text])).strip()
            if current_text and len(candidate) > self.args.replay_subtitle_block_chars:
                subtitle_blocks += self.add_text_block(" ".join(current_text), current_start, current_end)
                current_text = [text]
                current_start = seg_start
            else:
                current_text.append(text)
            current_end = seg_end
        if current_text and current_start is not None:
            subtitle_blocks += self.add_text_block(" ".join(current_text), current_start, current_end)

        video_blocks = self.add_video_segment(video_path, start_time, end_time)
        return {"video_blocks": video_blocks, "subtitle_blocks": subtitle_blocks}

    def add_video_segment(self, video_path: Path, start_time: float, end_time: float) -> int:
        vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        fps = float(vr.get_avg_fps()) or 1.0
        total = len(vr)
        start_frame = max(0, min(total - 1, int(start_time * fps)))
        end_frame = max(start_frame + 1, min(total, int(end_time * fps)))
        span = max(1, end_frame - start_frame)
        requested = max(1, int((end_time - start_time) * max(self.args.sample_fps, 0.001)))
        max_blocks = max(0, int(self.args.replay_max_new_video_blocks_per_turn))
        num_frames = min(span, requested, max_blocks) if max_blocks > 0 else min(span, requested)
        if num_frames <= 0:
            return 0
        if num_frames == 1:
            indices = [end_frame - 1]
        else:
            indices = [int(start_frame + i * (span - 1) / (num_frames - 1)) for i in range(num_frames)]
        batch_size = max(1, int(self.args.replay_encode_batch_size))
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            frames = [Image.fromarray(frame) for frame in vr.get_batch(batch_indices).asnumpy()]
            timestamps = [idx / fps for idx in batch_indices]
            self.add_video_blocks(frames, timestamps)
        return len(indices)

    def retrieve(self, question: str, video_topk: int, subtitle_topk: int) -> Tuple[List[ReplayBlock], Dict[str, Any]]:
        if not self.blocks:
            return [], {"selected": []}
        q_embeds = self.text_embeds(question)
        q_vec = normalize_vector(q_embeds)
        q_words = words(question)
        scored = []
        max_end = max(b.end for b in self.blocks)
        for block in self.blocks:
            dense_score = float(torch.dot(q_vec, block.retrieval_vector))
            lexical = len(q_words & words(block.retrieval_text))
            recency = block.end / max(max_end, 1.0)
            if block.kind == "subtitle":
                score = 0.25 * dense_score + 0.18 * lexical + 0.58 * recency
            else:
                score = 0.55 * dense_score + 0.40 * recency
            scored.append((score, block))

        chunk_size = max(1, int(getattr(self.args, "replay_retrieve_chunk_size", 1)))
        video_blocks = [item for item in scored if item[1].kind == "video"]
        subtitle_blocks = [item for item in scored if item[1].kind == "subtitle"]
        selected = self.select_rekv_blocks(subtitle_blocks, subtitle_topk, chunk_size)
        selected += self.select_rekv_blocks(video_blocks, video_topk, chunk_size)

        # Pair subtitle hits with nearest video frames and video hits with nearby subtitle chunks.
        paired: List[ReplayBlock] = []
        all_video = [b for b in self.blocks if b.kind == "video"]
        all_subtitle = [b for b in self.blocks if b.kind == "subtitle"]
        for block in selected:
            if block.kind == "subtitle" and all_video:
                paired.extend(sorted(all_video, key=lambda item: abs(item.start - block.start))[:2])
            if block.kind == "video" and all_subtitle:
                paired.extend(sorted(all_subtitle, key=lambda item: abs(item.start - block.start))[:1])
        selected.extend(paired)

        dedup = {block.block_id: block for block in selected}
        ordered = sorted(dedup.values(), key=lambda block: (block.start, 0 if block.kind == "video" else 1, block.block_id))
        debug = {
            "selected": [
                {
                    "id": block.block_id,
                    "kind": block.kind,
                    "start": block.start,
                    "end": block.end,
                    "text": block.retrieval_text[:500],
                }
                for block in ordered
            ],
            "num_blocks_total": len(self.blocks),
            "num_selected": len(ordered),
        }
        return ordered, debug


@dataclass
class HybridKVBlock:
    block_id: int
    kind: str
    start: float
    end: float
    kv_slices: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    key_reps: Dict[int, torch.Tensor]
    length: int
    retrieval_vector: torch.Tensor
    retrieval_text: str


@dataclass
class Qwen35ReKVCacheLayer:
    keys: Optional[torch.Tensor] = None
    values: Optional[torch.Tensor] = None
    conv_states: Optional[torch.Tensor] = None
    recurrent_states: Optional[torch.Tensor] = None


class Qwen35ReKVStreamingCache:
    """Qwen3.5 cache with ReKV-style bounded full-attention history.

    Full-attention layers only keep a local KV window on GPU; already emitted
    global blocks live in HybridKVBlock CPU tensors. Linear-attention layers use
    the native constant-size conv/recurrent states.
    """

    is_compileable = False

    def __init__(self, config: Any, local_tokens: int) -> None:
        self.layer_types = config.layer_types
        self.transformer_layers = [
            i for i in range(config.num_hidden_layers) if self.layer_types[i] == "full_attention"
        ]
        self.last_linear_layer = len(self.layer_types) - 1 - self.layer_types[::-1].index("linear_attention")
        self.layers = [Qwen35ReKVCacheLayer() for _ in range(config.num_hidden_layers)]
        self.conv_states = [None for _ in range(config.num_hidden_layers)]
        self.recurrent_states = [None for _ in range(config.num_hidden_layers)]
        self.key_cache = [None for _ in range(config.num_hidden_layers)]
        self.value_cache = [None for _ in range(config.num_hidden_layers)]
        self.local_tokens = max(1, int(local_tokens))
        self.seen_tokens = 0

    def __len__(self) -> int:
        return len(self.layer_types)

    def has_previous_state(self, layer_idx: Optional[int] = None) -> bool:
        if layer_idx is not None:
            layer = self.layers[int(layer_idx)]
            return layer.conv_states is not None and layer.recurrent_states is not None
        return any(layer.conv_states is not None and layer.recurrent_states is not None for layer in self.layers)

    def update_conv_state(self, conv_state: torch.Tensor, layer_idx: int) -> None:
        self.layers[layer_idx].conv_states = conv_state
        self.conv_states[layer_idx] = conv_state

    def update_recurrent_state(self, recurrent_state: torch.Tensor, layer_idx: int) -> None:
        self.layers[layer_idx].recurrent_states = recurrent_state
        self.recurrent_states[layer_idx] = recurrent_state

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.key_cache[layer_idx] is None:
            key_cache = key_states
            value_cache = value_states
        else:
            key_cache = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            value_cache = torch.cat([self.value_cache[layer_idx], value_states], dim=2)
        if key_cache.shape[-2] > self.local_tokens:
            key_cache = key_cache[:, :, -self.local_tokens :, :].contiguous()
            value_cache = value_cache[:, :, -self.local_tokens :, :].contiguous()
        self.key_cache[layer_idx] = key_cache
        self.value_cache[layer_idx] = value_cache
        self.layers[layer_idx].keys = key_cache
        self.layers[layer_idx].values = value_cache
        return key_cache, value_cache

    def advance(self, length: int) -> None:
        self.seen_tokens += int(length)

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        layer_idx = self.transformer_layers[0] if layer_idx not in self.transformer_layers else int(layer_idx)
        cache = self.layers[layer_idx].keys if layer_idx < len(self.layers) else None
        return 0 if cache is None else int(cache.shape[-2])

    def get_mask_sizes(self, cache_position: Any, layer_idx: int) -> Tuple[int, int]:
        if isinstance(cache_position, torch.Tensor):
            query_len = int(cache_position.shape[0])
            start = int(cache_position[0].item()) if query_len else self.seen_tokens
        else:
            query_len = int(cache_position)
            start = self.seen_tokens
        end = start + query_len
        kv_offset = max(0, end - self.local_tokens)
        kv_length = end - kv_offset
        return kv_length, kv_offset

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        for layer_idx in range(len(self.key_cache)):
            if self.key_cache[layer_idx] is not None:
                device = self.key_cache[layer_idx].device
                index = beam_idx.to(device)
                self.key_cache[layer_idx] = self.key_cache[layer_idx].index_select(0, index)
                self.value_cache[layer_idx] = self.value_cache[layer_idx].index_select(0, index)
                self.layers[layer_idx].keys = self.key_cache[layer_idx]
                self.layers[layer_idx].values = self.value_cache[layer_idx]
            if self.conv_states[layer_idx] is not None:
                device = self.conv_states[layer_idx].device
                index = beam_idx.to(device)
                self.conv_states[layer_idx] = self.conv_states[layer_idx].index_select(0, index)
                self.recurrent_states[layer_idx] = self.recurrent_states[layer_idx].index_select(0, index)
                self.layers[layer_idx].conv_states = self.conv_states[layer_idx]
                self.layers[layer_idx].recurrent_states = self.recurrent_states[layer_idx]


class Qwen35HybridKVMemory(Qwen35ReplayMemory):
    """Store retrieved blocks as external full-attention KV memory."""

    def __init__(self, processor: Any, model: Any, args: argparse.Namespace) -> None:
        super().__init__(processor, model, args)
        enable_qwen35_retrieved_kv_attention(model)
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen35_mod

        self.cache_cls = getattr(qwen35_mod, "DynamicCache", DynamicCache)
        self.cache_config = language_model(model).config
        self.video_blocks: List[HybridKVBlock] = []
        self.subtitle_blocks: List[HybridKVBlock] = []
        self.subtitle_video_alignments: List[Dict[str, int]] = []
        self.video_total_length = 0
        self.subtitle_total_length = 0
        self.full_attention_layers = [
            idx for idx, layer_type in enumerate(self.cache_config.layer_types) if layer_type == "full_attention"
        ]
        self.video_offline_cache = self._new_streaming_cache()
        self.subtitle_offline_cache = self._new_streaming_cache()
        self.video_offline_cache_length = 0
        self.subtitle_offline_cache_length = 0
        self.video_init_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
        self.subtitle_init_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
        self.video_init_length = 0
        self.subtitle_init_length = 0
        self.init_prompt_text = "<|im_start|>system\nYou are a helpful assistant.<|im_end|><|im_start|>user "

    @property
    def total_length(self) -> int:
        return int(self.video_total_length + self.subtitle_total_length)

    @property
    def kv_blocks(self) -> List[HybridKVBlock]:
        return self.video_blocks + self.subtitle_blocks

    def _new_streaming_cache(self) -> Qwen35ReKVStreamingCache:
        return Qwen35ReKVStreamingCache(
            self.cache_config,
            local_tokens=max(1, int(getattr(self.args, "replay_local_tokens", 15000))),
        )

    def _cache_state(self, kind: str) -> Tuple[Qwen35ReKVStreamingCache, int]:
        if kind == "subtitle":
            return self.subtitle_offline_cache, self.subtitle_offline_cache_length
        return self.video_offline_cache, self.video_offline_cache_length

    def _set_cache_state(self, kind: str, cache: Qwen35ReKVStreamingCache, length: int) -> None:
        if kind == "subtitle":
            self.subtitle_offline_cache = cache
            self.subtitle_offline_cache_length = int(length)
        else:
            self.video_offline_cache = cache
            self.video_offline_cache_length = int(length)

    def _ensure_init_cache(self, kind: str) -> None:
        if kind == "subtitle" and self.subtitle_init_kv is not None:
            return
        if kind != "subtitle" and self.video_init_kv is not None:
            return
        init_embeds = self.text_embeds(self.init_prompt_text)
        init_kv, init_length = self._stream_embeddings_to_cache(init_embeds, kind, initialize=False)
        if kind == "subtitle":
            self.subtitle_init_kv = init_kv
            self.subtitle_init_length = init_length
        else:
            self.video_init_kv = init_kv
            self.video_init_length = init_length

    def _stream_embeddings_to_cache(
        self,
        embeddings: torch.Tensor,
        kind: str,
        *,
        initialize: bool = True,
    ) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], int]:
        if initialize:
            self._ensure_init_cache(kind)
        if embeddings.ndim == 2:
            embeddings = embeddings.unsqueeze(0)
        embeddings = embeddings.to(device=self.device, dtype=self.dtype)

        block_length = int(embeddings.shape[1])
        offline_cache, offline_cache_length = self._cache_state(kind)
        start_position = int(offline_cache_length)
        end_position = start_position + block_length
        full_attention_modules = [
            language_model(self.model).layers[layer_idx].self_attn for layer_idx in self.full_attention_layers
        ]
        for attn in full_attention_modules:
            attn._rekv_capture_pre_rope_kv = True
            attn._rekv_pre_rope_kv = None
        try:
            with torch.inference_mode():
                outputs = language_model(self.model)(
                    inputs_embeds=embeddings,
                    attention_mask=None,
                    past_key_values=offline_cache,
                    cache_position=torch.arange(start_position, end_position, dtype=torch.long, device=self.device),
                    use_cache=True,
                )
            offline_cache = outputs.past_key_values
        finally:
            for attn in full_attention_modules:
                attn._rekv_capture_pre_rope_kv = False
        self._set_cache_state(kind, offline_cache, end_position)
        if hasattr(offline_cache, "advance"):
            offline_cache.advance(block_length)
        if kind == "subtitle":
            self.subtitle_total_length += block_length
        else:
            self.video_total_length += block_length

        kv_slices: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for layer_idx in self.full_attention_layers:
            captured = getattr(language_model(self.model).layers[layer_idx].self_attn, "_rekv_pre_rope_kv", None)
            if captured is None:
                continue
            key, value = captured
            kv_slices[layer_idx] = (
                key.detach().to("cpu"),
                value.detach().to("cpu"),
            )
        return kv_slices, block_length

    def _add_hybrid_blocks_streaming(
        self,
        kind: str,
        starts: Sequence[float],
        ends: Sequence[float],
        block_embeddings: Sequence[torch.Tensor],
        retrieval_texts: Sequence[str],
    ) -> int:
        if not block_embeddings:
            return 0
        target_blocks = self.subtitle_blocks if kind == "subtitle" else self.video_blocks
        block_lengths = [int(emb.shape[0]) for emb in block_embeddings]
        batch_embeddings = torch.cat([emb.detach() for emb in block_embeddings], dim=0)
        begin = time.time()
        first_block_id = len(target_blocks)
        if self.args.debug:
            tqdm.write(
                f"[hybrid_kv] stream {kind} blocks {first_block_id}-{first_block_id + len(block_embeddings) - 1} "
                f"count={len(block_embeddings)} tokens={int(batch_embeddings.shape[0])}"
            )
        batch_kv_slices, batch_length = self._stream_embeddings_to_cache(batch_embeddings, kind)
        offset = 0
        for start, end, embeddings, retrieval_text, block_length in zip(
            starts, ends, block_embeddings, retrieval_texts, block_lengths
        ):
            kv_slices: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            key_reps: Dict[int, torch.Tensor] = {}
            for layer_idx, (key, value) in batch_kv_slices.items():
                key_slice = key[:, :, offset : offset + block_length, :].contiguous()
                value_slice = value[:, :, offset : offset + block_length, :].contiguous()
                kv_slices[layer_idx] = (
                    key_slice,
                    value_slice,
                )
                attn = language_model(self.model).layers[layer_idx].self_attn
                key_reps[layer_idx] = block_key_rep(attn, key_slice)[0]
            target_blocks.append(
                HybridKVBlock(
                    block_id=len(target_blocks),
                    kind=kind,
                    start=float(start),
                    end=float(end),
                    kv_slices=kv_slices,
                    key_reps=key_reps,
                    length=block_length,
                    retrieval_vector=normalize_vector(embeddings),
                    retrieval_text=retrieval_text,
                )
            )
            offset += block_length
        if self.args.debug:
            tqdm.write(
                f"[hybrid_kv] stored {kind} blocks {first_block_id}-{len(target_blocks) - 1} "
                f"tokens={batch_length} elapsed={time.time() - begin:.2f}s stream_tokens={self.total_length}"
            )
        return len(block_embeddings)

    def _add_hybrid_block(self, kind: str, start: float, end: float, embeddings: torch.Tensor, retrieval_text: str) -> None:
        self._add_hybrid_blocks_streaming(kind, [start], [end], [embeddings], [retrieval_text])

    def add_text_block(self, text: str, start: float, end: float) -> int:
        text = str(text or "").strip()
        if not text:
            return 0
        payload = f"[Transcript {start:.2f}s-{end:.2f}s]\n{text}\n"
        items = self.fixed_text_block_items(payload)
        blocks = [embeds for embeds, _ in items]
        retrieval_texts = [(block_text or text[:500]) for _, block_text in items]
        return self._add_hybrid_blocks_streaming(
            "subtitle",
            [start] * len(blocks),
            [end] * len(blocks),
            blocks,
            retrieval_texts,
        )

    def add_video_blocks(self, frames: Sequence[Image.Image], timestamps: Sequence[float]) -> None:
        if not frames:
            return
        base_image_processor = getattr(self.processor, "image_processor", self.processor)
        processed_frames = list(frames)
        if self.args.max_pixels and self.args.max_pixels > 0:
            processed_frames = []
            for frame in frames:
                pixels = max(1, frame.width * frame.height)
                scale = min(1.0, math.sqrt(float(self.args.max_pixels) / float(pixels)))
                if scale < 1.0:
                    new_size = (max(1, int(frame.width * scale)), max(1, int(frame.height * scale)))
                    processed_frames.append(frame.resize(new_size, Image.Resampling.BICUBIC))
                else:
                    processed_frames.append(frame)
        image_kwargs: Dict[str, Any] = {}
        if self.args.min_pixels and self.args.min_pixels > 0:
            image_kwargs["min_pixels"] = int(self.args.min_pixels)
        if self.args.max_pixels and self.args.max_pixels > 0:
            image_kwargs["max_pixels"] = int(self.args.max_pixels)
        try:
            processed = base_image_processor(images=processed_frames, return_tensors="pt", **image_kwargs)
        except TypeError:
            processed = base_image_processor(images=processed_frames, return_tensors="pt")
        if self.args.debug:
            tqdm.write(f"[hybrid_kv] image_processor frames={len(frames)} pixel_values={tuple(processed['pixel_values'].shape)}")
        pixel_values = processed["pixel_values"].to(device=self.device, dtype=self.dtype)
        image_grid_thw = processed.get("image_grid_thw")
        image_grid_thw = image_grid_thw.to(self.device) if image_grid_thw is not None else None
        with torch.no_grad():
            image_outputs = self.model.model.get_image_features(
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                return_dict=True,
            )
            visuals = list(image_outputs.pooler_output)
        block_embeddings = [self.resize_video_block(visual.detach()) for visual in visuals]
        self._add_hybrid_blocks_streaming(
                "video",
                [float(timestamp) for timestamp in timestamps],
                [float(timestamp) for timestamp in timestamps],
                block_embeddings,
                [f"video frame at {timestamp:.2f}s" for timestamp in timestamps],
        )

    def add_segment(
        self,
        video_path: Path,
        subtitle_segments: Sequence[Dict[str, Any]],
        start_time: float,
        end_time: float,
    ) -> Dict[str, Any]:
        if end_time <= start_time:
            return {"video_blocks": 0, "subtitle_blocks": 0}

        video_start_block = len(self.video_blocks)
        subtitle_start_block = len(self.subtitle_blocks)
        subtitle_blocks = 0
        current_text: List[str] = []
        current_start: Optional[float] = None
        current_end = start_time
        for seg in subtitle_segments:
            seg_start = safe_float(seg.get("start"))
            seg_end = safe_float(seg.get("end"))
            text = str(seg.get("text") or "").strip()
            if seg_start is None or seg_end is None or not text:
                continue
            if seg_end <= start_time or seg_start > end_time:
                continue
            clipped_start = max(float(start_time), float(seg_start))
            clipped_end = min(float(end_time), float(seg_end))
            if current_start is None:
                current_start = clipped_start
            candidate = (" ".join(current_text + [text])).strip()
            if current_text and len(candidate) > self.args.replay_subtitle_block_chars:
                subtitle_blocks += self.add_text_block(" ".join(current_text), current_start, current_end)
                current_text = [text]
                current_start = clipped_start
            else:
                current_text.append(text)
            current_end = clipped_end
        if current_text and current_start is not None:
            subtitle_blocks += self.add_text_block(" ".join(current_text), current_start, current_end)

        video_blocks = self.add_video_segment(video_path, start_time, end_time)
        if video_blocks > 0 and subtitle_blocks > 0:
            self.subtitle_video_alignments.append(
                {
                    "video_start": video_start_block,
                    "video_end": video_start_block + video_blocks,
                    "subtitle_start": subtitle_start_block,
                    "subtitle_end": subtitle_start_block + subtitle_blocks,
                }
            )
        return {"video_blocks": video_blocks, "subtitle_blocks": subtitle_blocks}

    def add_video_segment(self, video_path: Path, start_time: float, end_time: float) -> int:
        vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        fps = float(vr.get_avg_fps()) or 1.0
        total = len(vr)
        duration = float(total) / fps if fps > 0 else 0.0
        if self.args.sample_fps <= 0:
            sampled_indices = list(range(total))
        else:
            step = max(1, int(round(fps / max(float(self.args.sample_fps), 0.001))))
            sampled_indices = list(range(0, total, step))
        if not sampled_indices:
            return 0
        start_sample = timestamp_to_sampled_frame(start_time, duration, len(sampled_indices), self.args.sample_fps) or 0
        end_sample = timestamp_to_sampled_frame(end_time, duration, len(sampled_indices), self.args.sample_fps) or start_sample
        start_sample = max(0, min(len(sampled_indices), int(start_sample)))
        end_sample = max(start_sample, min(len(sampled_indices), int(end_sample)))
        positions = list(range(start_sample, end_sample))
        max_blocks = max(0, int(self.args.replay_max_new_video_blocks_per_turn))
        if max_blocks > 0 and len(positions) > max_blocks:
            if max_blocks == 1:
                positions = [positions[len(positions) // 2]]
            else:
                positions = [
                    positions[min(len(positions) - 1, int(round(i * (len(positions) - 1) / (max_blocks - 1))))]
                    for i in range(max_blocks)
                ]
        if not positions:
            return 0
        indices = [sampled_indices[pos] for pos in positions]
        batch_size = max(1, int(self.args.replay_encode_batch_size))
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            frames = [Image.fromarray(frame) for frame in vr.get_batch(batch_indices).asnumpy()]
            timestamps = [idx / fps for idx in batch_indices]
            self.add_video_blocks(frames, timestamps)
        return len(indices)

    def capture_query_reps(self, question: str) -> Dict[int, torch.Tensor]:
        token_ids = self.processor.tokenizer(question, return_tensors="pt").input_ids.to(self.device)
        modules = [language_model(self.model).layers[layer_idx].self_attn for layer_idx in self.full_attention_layers]
        for attn in modules:
            attn._rekv_capture_query_rep = True
            attn._rekv_query_rep = None
        try:
            with torch.inference_mode():
                language_model(self.model)(input_ids=token_ids, use_cache=False)
        finally:
            for attn in modules:
                attn._rekv_capture_query_rep = False
        reps: Dict[int, torch.Tensor] = {}
        for layer_idx in self.full_attention_layers:
            rep = getattr(language_model(self.model).layers[layer_idx].self_attn, "_rekv_query_rep", None)
            if rep is not None:
                reps[layer_idx] = rep[0].detach().cpu()
        return reps

    def _select_blocks_by_layer(
        self,
        blocks: Sequence[HybridKVBlock],
        query_reps: Dict[int, torch.Tensor],
        topk: int,
        chunk_size: int,
    ) -> Dict[int, List[HybridKVBlock]]:
        if topk <= 0 or not blocks:
            return {layer_idx: [] for layer_idx in self.full_attention_layers}
        out: Dict[int, List[HybridKVBlock]] = {}
        for layer_idx in self.full_attention_layers:
            q_rep = query_reps.get(layer_idx)
            if q_rep is None:
                out[layer_idx] = []
                continue
            scored: List[Tuple[float, HybridKVBlock]] = []
            q_vec = q_rep.float().flatten()
            for block in blocks:
                key_rep = block.key_reps.get(layer_idx)
                if key_rep is None or key_rep.numel() != q_vec.numel():
                    continue
                scored.append((float(torch.dot(q_vec, key_rep.float().flatten())), block))
            out[layer_idx] = self.select_rekv_blocks(scored, topk, chunk_size)
        return out

    def _blocks_for_indices(
        self,
        blocks: Sequence[HybridKVBlock],
        indices: Sequence[int],
    ) -> List[HybridKVBlock]:
        by_id = {block.block_id: block for block in blocks}
        return [by_id[idx] for idx in sorted(set(int(i) for i in indices)) if idx in by_id]

    def _first_layer_blocks(self, by_layer: Dict[int, List[HybridKVBlock]]) -> List[HybridKVBlock]:
        for layer_idx in self.full_attention_layers:
            if by_layer.get(layer_idx):
                return by_layer[layer_idx]
        return []

    def _cap_indices(self, indices: Sequence[int], max_items: int) -> List[int]:
        if max_items is not None and int(max_items) <= 0:
            return []
        capped: List[int] = []
        seen: set[int] = set()
        for idx in indices:
            if idx is None:
                continue
            value = int(idx)
            if value < 0 or value in seen:
                continue
            capped.append(value)
            seen.add(value)
            if max_items is not None and len(capped) >= int(max_items):
                break
        return capped

    def _uniform_cap_indices(self, indices: Sequence[int], max_items: int) -> List[int]:
        if max_items is not None and int(max_items) <= 0:
            return []
        unique: List[int] = []
        seen: set[int] = set()
        for idx in indices:
            if idx is None:
                continue
            value = int(idx)
            if value < 0 or value in seen:
                continue
            unique.append(value)
            seen.add(value)
        if max_items is None or len(unique) <= int(max_items):
            return unique
        max_items = int(max_items)
        if max_items == 1:
            return [unique[len(unique) // 2]]
        return [
            unique[min(len(unique) - 1, int(round(i * (len(unique) - 1) / (max_items - 1))))]
            for i in range(max_items)
        ]

    def paired_subtitle_indices_for_video(self, video_indices: Sequence[int], radius: int = 1) -> List[int]:
        paired: List[int] = []
        radius = max(0, int(radius))
        for video_idx in video_indices:
            for item in self.subtitle_video_alignments:
                if not (item["video_start"] <= video_idx < item["video_end"]):
                    continue
                video_span = max(1, item["video_end"] - item["video_start"])
                subtitle_span = max(1, item["subtitle_end"] - item["subtitle_start"])
                rel = (video_idx - item["video_start"]) / video_span
                center = item["subtitle_start"] + min(subtitle_span - 1, int(rel * subtitle_span))
                paired.extend(range(max(item["subtitle_start"], center - radius), min(item["subtitle_end"], center + radius + 1)))
        return paired

    def paired_video_indices_for_subtitle(self, subtitle_indices: Sequence[int], radius: int = 2) -> List[int]:
        paired: List[int] = []
        radius = max(0, int(radius))
        for subtitle_idx in subtitle_indices:
            for item in self.subtitle_video_alignments:
                if not (item["subtitle_start"] <= subtitle_idx < item["subtitle_end"]):
                    continue
                video_span = max(1, item["video_end"] - item["video_start"])
                subtitle_span = max(1, item["subtitle_end"] - item["subtitle_start"])
                rel = (subtitle_idx - item["subtitle_start"]) / subtitle_span
                center = item["video_start"] + min(video_span - 1, int(rel * video_span))
                paired.extend(range(max(item["video_start"], center - radius), min(item["video_end"], center + radius + 1)))
        return paired

    def retrieve_hybrid(
        self,
        question: str,
        video_topk: int,
        subtitle_topk: int,
    ) -> Tuple[Dict[int, List[HybridKVBlock]], Dict[int, List[HybridKVBlock]], Dict[str, Any]]:
        self._ensure_init_cache("video")
        if not self.video_blocks and not self.subtitle_blocks:
            return {}, {}, {"selected": []}
        query_reps = self.capture_query_reps(question)
        chunk_size = max(1, int(getattr(self.args, "replay_retrieve_chunk_size", 1)))
        video_by_layer = self._select_blocks_by_layer(self.video_blocks, query_reps, video_topk, chunk_size)
        subtitle_by_layer = self._select_blocks_by_layer(self.subtitle_blocks, query_reps, subtitle_topk, chunk_size)
        anchor_video = self._first_layer_blocks(video_by_layer)
        anchor_subtitle = self._first_layer_blocks(subtitle_by_layer)

        pair_enabled = bool(getattr(self.args, "hybrid_subtitle_pair_retrieval", True))
        if pair_enabled and self.subtitle_blocks:
            video_ids = [block.block_id for block in anchor_video]
            subtitle_ids = [block.block_id for block in anchor_subtitle]
            expanded_video = self._cap_indices(
                video_ids + self.paired_video_indices_for_subtitle(
                    subtitle_ids,
                    radius=getattr(self.args, "hybrid_paired_video_radius", 2),
                ),
                video_topk,
            )
            paired_subtitle_ids = self.paired_subtitle_indices_for_video(
                video_ids,
                radius=getattr(self.args, "hybrid_paired_subtitle_radius", 1),
            )
            expanded_subtitle = self._uniform_cap_indices(
                paired_subtitle_ids + subtitle_ids,
                subtitle_topk,
            )
            if expanded_video:
                fixed_video = self._blocks_for_indices(self.video_blocks, expanded_video)
                video_by_layer = {layer_idx: fixed_video for layer_idx in self.full_attention_layers}
                anchor_video = fixed_video
            if expanded_subtitle:
                fixed_subtitle = self._blocks_for_indices(self.subtitle_blocks, expanded_subtitle)
                subtitle_by_layer = {layer_idx: fixed_subtitle for layer_idx in self.full_attention_layers}
                anchor_subtitle = fixed_subtitle

        ordered = sorted(
            anchor_video + anchor_subtitle,
            key=lambda block: (block.start, 0 if block.kind == "video" else 1, block.block_id),
        )
        debug = {
            "retrieval_mode": "rekv_query_key_topk",
            "selected": [
                {
                    "id": block.block_id,
                    "kind": block.kind,
                    "start": block.start,
                    "end": block.end,
                    "length": block.length,
                    "text": block.retrieval_text[:160],
                }
                for block in ordered
            ],
            "num_video_blocks_total": len(self.video_blocks),
            "num_subtitle_blocks_total": len(self.subtitle_blocks),
            "num_selected_video": len(anchor_video),
            "num_selected_subtitle": len(anchor_subtitle),
            "num_selected": len(ordered),
            "block_tokens": self.block_tokens,
            "retrieve_chunk_size": chunk_size,
            "subtitle_pair_retrieval": pair_enabled,
            "per_layer_selected": {
                str(layer_idx): {
                    "video": len(video_by_layer.get(layer_idx, [])),
                    "subtitle": len(subtitle_by_layer.get(layer_idx, [])),
                }
                for layer_idx in self.full_attention_layers
            },
        }
        return video_by_layer, subtitle_by_layer, debug

    def build_retrieved_kv(
        self,
        video_by_layer: Dict[int, List[HybridKVBlock]],
        subtitle_by_layer: Dict[int, List[HybridKVBlock]],
    ) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Dict[int, int]]:
        retrieved_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        memory_lengths: Dict[int, int] = {}
        for layer_idx in self.full_attention_layers:
            keys: List[torch.Tensor] = []
            values: List[torch.Tensor] = []
            if self.video_init_kv is not None and layer_idx in self.video_init_kv:
                init_key, init_value = self.video_init_kv[layer_idx]
                keys.append(init_key)
                values.append(init_value)
            selected_blocks = sorted(
                list(video_by_layer.get(layer_idx, [])) + list(subtitle_by_layer.get(layer_idx, [])),
                key=lambda block: (block.start, 0 if block.kind == "video" else 1, block.block_id),
            )
            for block in selected_blocks:
                if layer_idx in block.kv_slices:
                    key, value = block.kv_slices[layer_idx]
                    keys.append(key)
                    values.append(value)
            if not keys:
                continue
            key = torch.cat(keys, dim=2).to(self.device)
            value = torch.cat(values, dim=2).to(self.device)
            retrieved_kv[layer_idx] = (key, value)
            memory_lengths[layer_idx] = int(key.shape[-2])
        return retrieved_kv, memory_lengths


def split_qwen35_video_grid(inputs: Any) -> None:
    """Match Qwen3.5's per-timestamp video token groups to grid rows."""
    grid = inputs.get("video_grid_thw")
    token_types = inputs.get("mm_token_type_ids")
    if grid is None or token_types is None or grid.ndim != 2 or grid.shape[0] != 1:
        return
    types = token_types[0].tolist()
    video_groups = 0
    in_video = False
    for token_type in types:
        if token_type == 2 and not in_video:
            video_groups += 1
            in_video = True
        elif token_type != 2:
            in_video = False
    temporal = int(grid[0, 0].item())
    if video_groups <= 1 or temporal != video_groups:
        return
    split_grid = grid.repeat(video_groups, 1)
    split_grid[:, 0] = 1
    inputs["video_grid_thw"] = split_grid


def load_qwen35(args: argparse.Namespace) -> Tuple[Any, Any]:
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        local_files_only=os.environ.get("HF_HUB_OFFLINE", "0") == "1",
        trust_remote_code=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        local_files_only=os.environ.get("HF_HUB_OFFLINE", "0") == "1",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    return processor, model


def generation_stop_token_ids(processor: Any, model: Any) -> set[int]:
    """Return every EOS id declared by the model's native generation config.

    Newer Qwen chat models declare both ``<|im_end|>`` and
    ``<|endoftext|>`` as EOS tokens. ``tokenizer.eos_token_id`` exposes only
    the latter, so hand-written decoding loops must also read
    ``model.generation_config.eos_token_id`` to match ``model.generate``.
    """
    stop_ids: set[int] = set()
    sources = (
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
        getattr(getattr(processor, "tokenizer", None), "eos_token_id", None),
    )
    for value in sources:
        if value is None:
            continue
        values = value if isinstance(value, (list, tuple, set)) else (value,)
        for token_id in values:
            if token_id is not None:
                stop_ids.add(int(token_id))
    return stop_ids


def subtitle_prefix(
    video_path: Path,
    precomputed_asr_dir: Optional[Path],
    end_time: Optional[float],
    max_chars: int,
) -> Tuple[str, int]:
    if end_time is None or end_time <= 0:
        return "", 0
    segments = load_precomputed_subtitle_segments(video_path, precomputed_asr_dir)
    text, used = format_subtitle_window(segments, 0.0, end_time)
    if max_chars > 0 and len(text) > max_chars:
        text = "Transcript memory for the visible video prefix, truncated to the most recent lines:\n" + text[-max_chars:]
    return text, len(used)


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[A-Za-z0-9']+", text.lower()) if len(w) > 2}


def retrieve_subtitle_segments(
    video_path: Path,
    precomputed_asr_dir: Optional[Path],
    question: str,
    end_time: Optional[float],
    max_lines: int,
) -> List[Dict[str, Any]]:
    if end_time is None or end_time <= 0 or max_lines <= 0:
        return []
    q_words = words(question)
    candidates = [
        seg
        for seg in load_precomputed_subtitle_segments(video_path, precomputed_asr_dir)
        if safe_float(seg.get("end")) is not None and float(seg["end"]) <= end_time
    ]
    scored = []
    for idx, seg in enumerate(candidates):
        text = str(seg.get("text") or "")
        overlap = len(q_words & words(text))
        recency = float(seg.get("end") or 0.0) / max(float(end_time), 1.0)
        scored.append((overlap, recency, idx, seg))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected = [item[3] for item in scored[:max_lines]]
    selected.sort(key=lambda seg: float(seg.get("start") or 0.0))
    return selected


def format_retrieved_subtitles(segments: Sequence[Dict[str, Any]]) -> str:
    if not segments:
        return ""
    lines = []
    for seg in segments:
        start = safe_float(seg.get("start")) or 0.0
        end = safe_float(seg.get("end")) or start
        text = str(seg.get("text") or "").strip()
        if text:
            lines.append(f"[{start:.2f}s-{end:.2f}s] {text}")
    if not lines:
        return ""
    return "Retrieved transcript memory:\n" + "\n".join(lines)


def sample_retrieved_frames(
    video_path: Path,
    end_time: Optional[float],
    subtitle_segments: Sequence[Dict[str, Any]],
    max_frames: int,
) -> List[Image.Image]:
    if max_frames <= 0:
        return []
    vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
    fps = float(vr.get_avg_fps()) or 1.0
    total = len(vr)
    max_index = total - 1
    if end_time is not None:
        max_index = max(0, min(max_index, int(end_time * fps)))

    indices: List[int] = []
    for seg in subtitle_segments:
        start = safe_float(seg.get("start"))
        end = safe_float(seg.get("end"))
        if start is None or end is None:
            continue
        mid = (start + end) / 2.0
        center = max(0, min(max_index, int(mid * fps)))
        indices.extend([center])
        if len(indices) >= max_frames:
            break

    remaining = max_frames - len(indices)
    if remaining > 0:
        if remaining == 1:
            indices.append(max_index)
        else:
            indices.extend(int(i * max_index / (remaining - 1)) for i in range(remaining))

    indices = sorted(set(max(0, min(max_index, int(idx))) for idx in indices))[:max_frames]
    if not indices:
        return []
    frames = vr.get_batch(indices).asnumpy()
    return [Image.fromarray(frame) for frame in frames]


def format_dialogue_history(history: Sequence[Dict[str, str]]) -> str:
    if not history:
        return ""
    lines = ["Previous dialogue context:"]
    pair_idx = 1
    pending_question: Optional[str] = None
    for item in history:
        role = item.get("role")
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            pending_question = content
        elif role == "assistant":
            if pending_question is not None:
                lines.append(f"Turn {pair_idx} question: {pending_question}")
                lines.append(f"Turn {pair_idx} answer: {content}")
                pair_idx += 1
                pending_question = None
            else:
                lines.append(f"Previous answer: {content}")
        else:
            lines.append(content)
    if len(lines) == 1:
        return ""
    return "\n".join(lines)


def clean_text_generation(text: str) -> str:
    answer = str(text or "").strip()
    if "</think>" in answer:
        answer = answer.split("</think>", 1)[1].strip()
    if answer.startswith("<think>"):
        answer = answer.replace("<think>", "", 1).strip()
    if answer.lower().startswith("answer:"):
        answer = answer.split(":", 1)[1].strip()
    return answer.strip()


@torch.inference_mode()
def generate_text_only(
    *,
    processor: Any,
    model: Any,
    messages: Sequence[Dict[str, str]],
    max_new_tokens: int,
    temperature: float = 0.0,
    top_p: Optional[float] = None,
) -> str:
    text = processor.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = processor(text=[text], padding=True, return_tensors="pt")
    inputs = inputs.to(model_device(model))
    generation_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
    }
    if temperature > 0:
        generation_kwargs["temperature"] = temperature
    if top_p is not None:
        generation_kwargs["top_p"] = top_p
    output_ids = model.generate(**inputs, **generation_kwargs)
    new_tokens = output_ids[:, inputs.input_ids.shape[1]:]
    decoded = processor.tokenizer.batch_decode(
        new_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return clean_text_generation(decoded)


def normalize_managed_dialogue_context(text: str, max_chars: int) -> str:
    cleaned = clean_text_generation(text)
    if not cleaned:
        return ""

    cleaned = re.sub(r"(?is)<think>.*?</think>", "", cleaned)
    cleaned = cleaned.replace("<think>", "").replace("</think>", "").strip()
    if not cleaned:
        return ""

    def is_empty_context(value: str) -> bool:
        lowered = value.strip().lower().strip(" .:-")
        for marker in (
            "no relevant prior dialogue context",
            "no relevant prior context",
            "no relevant context",
            "none",
            "n/a",
        ):
            if lowered.startswith(marker):
                return True
        return False

    if is_empty_context(cleaned):
        return ""

    use_context_match = re.search(r"(?im)^\s*USE_CONTEXT\s*:\s*(yes|true|no|false)\s*$", cleaned)
    if use_context_match is None:
        return ""
    if use_context_match.group(1).lower() in {"no", "false"}:
        return ""

    header_matches = list(re.finditer(r"(?i)relevant prior dialogue context\s*:", cleaned))
    context_body = cleaned[header_matches[-1].end():].strip() if header_matches else cleaned
    if is_empty_context(context_body):
        return ""

    meta_markers = (
        "thinking process",
        "analyze the request",
        "role:",
        "task:",
        "constraints:",
        "return either",
        "if no relevant",
        "do not answer",
        "do not add",
        "be concise",
        "current question:",
        "dialogue history:",
        "previous dialogue context:",
        "relevant prior dialogue context",
        "use_context",
    )
    facts: List[str] = []
    seen: set[str] = set()
    for raw_line in context_body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lowered = line.lower().strip()
        if is_empty_context(line):
            continue
        if any(marker in lowered for marker in meta_markers):
            continue
        line = re.sub(r"^[-*•]\s*", "", line).strip()
        line = re.sub(r"^\d+[\).]\s*", "", line).strip()
        if re.match(r"(?i)^(turn\s+\d+\s+question|previous\s+question|question)\s*:", line):
            continue
        line = re.sub(
            r"(?i)^(turn\s+\d+\s+answer|previous\s+answer|answer)\s*:\s*",
            "",
            line,
        ).strip()
        lowered = line.lower().strip()
        if not line or is_empty_context(line) or any(marker in lowered for marker in meta_markers):
            continue
        key = re.sub(r"\s+", " ", lowered)
        if key in seen:
            continue
        seen.add(key)
        facts.append(line.rstrip(" .") + ".")
        if len(facts) >= 5:
            break

    if not facts:
        return ""

    cleaned = "Relevant prior dialogue facts selected from earlier QA:\n" + "\n".join(
        f"- {fact}" for fact in facts
    )
    if max_chars >= 0 and len(cleaned) > max_chars:
        truncated: List[str] = []
        total = len("Relevant prior dialogue facts selected from earlier QA:\n")
        for fact in facts:
            line = f"- {fact}"
            if total + len(line) + 1 > max_chars:
                break
            truncated.append(line)
            total += len(line) + 1
        cleaned = "Relevant prior dialogue facts selected from earlier QA:\n" + "\n".join(truncated)
    return cleaned.strip()


def manage_dialogue_context(
    *,
    processor: Any,
    model: Any,
    raw_history_text: str,
    question: str,
    max_new_tokens: int,
    max_chars: int,
) -> Tuple[str, Dict[str, Any]]:
    if not raw_history_text.strip():
        return "", {
            "enabled": True,
            "skipped": "empty_history",
            "raw_history_chars": 0,
            "managed_context_chars": 0,
        }
    prompt = (
        "You are a dialogue context manager for multi-turn video question answering.\n"
        "Select only prior dialogue facts that are directly useful for answering the current question. "
        "Do not answer the current question. Do not add new facts. "
        "Do not include reasoning, analysis, formatting instructions, or <think> tags.\n\n"
        f"Dialogue history:\n{raw_history_text}\n\n"
        f"Current question:\n{question}\n\n"
        "Return exactly one of these formats. Use YES only when the current question has a clear reference or continuity need that prior QA resolves.\n"
        "USE_CONTEXT: no\n"
        "No relevant prior context.\n"
        "or:\n"
        "USE_CONTEXT: yes\n"
        "Relevant prior dialogue context:\n"
        "- one concise factual prior QA fact\n"
        "- another concise factual prior QA fact\n"
    )
    messages = [{"role": "user", "content": prompt}]
    generated = generate_text_only(
        processor=processor,
        model=model,
        messages=messages,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_p=None,
    )
    managed = normalize_managed_dialogue_context(generated, max_chars=max_chars)
    return managed, {
        "enabled": True,
        "skipped": None,
        "raw_history_chars": len(raw_history_text),
        "raw_output": generated,
        "managed_context": managed,
        "managed_context_chars": len(managed),
        "max_new_tokens": max_new_tokens,
        "max_chars": max_chars,
    }


def build_turn_messages(
    *,
    video_path: Path,
    question: str,
    target_time: Optional[float],
    subtitle_text: str,
    sample_fps: float,
    max_video_frames: int,
    min_pixels: int,
    max_pixels: int,
    history: Sequence[Dict[str, str]],
    video_frames: Optional[Sequence[Image.Image]] = None,
    managed_context_text: str = "",
) -> List[Dict[str, Any]]:
    visible_until = f"{target_time:.2f}s" if target_time is not None else "the full video"
    prompt_parts = [
        "Answer the question using the visible video prefix and transcript. Be specific and concise.",
        f"Visible video range: 0.00s to {visible_until}.",
    ]
    if subtitle_text:
        prompt_parts.append(subtitle_text)
    if managed_context_text:
        prompt_parts.append(managed_context_text)
    prompt_parts.append(f"Question: {question}")
    prompt = "\n\n".join(prompt_parts)

    if managed_context_text:
        messages: List[Dict[str, Any]] = []
    else:
        messages = [{"role": item["role"], "content": item["content"]} for item in history]
    video_spec: Dict[str, Any] = {
        "type": "video",
        "video": list(video_frames) if video_frames is not None else str(video_path),
        "fps": sample_fps,
        "max_frames": max_video_frames,
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
    }
    if video_frames is None:
        video_spec["video_start"] = 0.0
    if target_time is not None and video_frames is None:
        video_spec["video_end"] = max(float(target_time), 0.1)
    messages.append(
        {
            "role": "user",
            "content": [
                video_spec,
                {"type": "text", "text": prompt},
            ],
        }
    )
    return messages


@torch.inference_mode()
def generate_answer(
    *,
    processor: Any,
    model: Any,
    messages: List[Dict[str, Any]],
    max_new_tokens: int,
    temperature: float,
    top_p: Optional[float],
) -> str:
    from qwen_vl_utils import process_vision_info

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    images, videos, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
    if isinstance(video_kwargs.get("fps"), list) and len(video_kwargs["fps"]) == 1:
        video_kwargs["fps"] = video_kwargs["fps"][0]
    inputs = processor(
        text=[text],
        images=images,
        videos=videos,
        padding=True,
        return_tensors="pt",
        **video_kwargs,
    )
    split_qwen35_video_grid(inputs)
    inputs = inputs.to(model_device(model))
    generation_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
    }
    if temperature > 0:
        generation_kwargs["temperature"] = temperature
    if top_p is not None:
        generation_kwargs["top_p"] = top_p
    generated = model.generate(**inputs, **generation_kwargs)
    generated = generated[:, inputs["input_ids"].shape[1] :]
    answer = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
    if "</think>" in answer:
        answer = answer.split("</think>", 1)[1].strip()
    return answer


def replay_prefill(
    *,
    model: Any,
    embeddings: torch.Tensor,
    past_key_values: Any,
    total_length: int,
) -> Tuple[Any, int, torch.Tensor]:
    device = model_device(model)
    dtype = next(model.parameters()).dtype
    if embeddings.ndim == 2:
        embeddings = embeddings.unsqueeze(0)
    embeddings = embeddings.to(device=device, dtype=dtype)
    new_length = int(embeddings.shape[1])
    attention_mask = torch.ones((1, total_length + new_length), dtype=torch.long, device=device)
    outputs = language_model(model)(
        inputs_embeds=embeddings,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        use_cache=True,
    )
    return outputs.past_key_values, total_length + new_length, outputs.last_hidden_state


@torch.inference_mode()
def build_text_chat_prompt(processor: Any, system_text: str, user_text: str) -> str:
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    tokenizer = processor.tokenizer
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return (
        f"<|im_start|>system\n{system_text}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def format_hybrid_selected_memory_text(retrieval_debug: Dict[str, Any], max_chars: int = 3000) -> str:
    selected = retrieval_debug.get("selected") or []
    if not selected:
        return "No retrieved memory blocks were selected."
    lines: List[str] = []
    seen: set[str] = set()
    visual_times: List[str] = []
    for item in selected:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "memory")
        start = item.get("start")
        end = item.get("end")
        text = str(item.get("text") or "").strip()
        if kind == "video":
            if isinstance(start, (int, float)):
                visual_times.append(f"{float(start):.2f}s")
            continue
        if not text:
            continue
        collapsed = " ".join(text.split())
        if collapsed in seen:
            continue
        seen.add(collapsed)
        if isinstance(start, (int, float)) and isinstance(end, (int, float)):
            prefix = f"[{kind} {float(start):.2f}s-{float(end):.2f}s]"
        else:
            prefix = f"[{kind}]"
        lines.append(f"{prefix} {collapsed}")
    if visual_times:
        unique_times = sorted(set(visual_times), key=lambda item: float(item[:-1]))
        lines.insert(0, "Retrieved visual KV frames at: " + ", ".join(unique_times[:48]))
    if not lines:
        return "Retrieved KV memory contains visual frame blocks but no transcript text snippets."
    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[:max_chars].rsplit("\n", 1)[0].strip() + "\n..."
    return out


def generate_answer_replay_cache(
    *,
    processor: Any,
    model: Any,
    memory: Qwen35ReplayMemory,
    question: str,
    max_new_tokens: int,
    history_text: str = "",
    retrieval_query: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    generation_started = time.time()
    effective_query = retrieval_query or question
    selected_blocks, retrieval_debug = memory.retrieve(
        effective_query,
        video_topk=max(0, int(memory.args.replay_retrieve_video_blocks)),
        subtitle_topk=max(0, int(memory.args.replay_retrieve_subtitle_blocks)),
    )

    preamble = (
        "<|im_start|>system\n"
        "You are a helpful video question answering assistant. The cached memory contains selected "
        "video frame embeddings and transcript snippets from the visible video prefix. Use the memory "
        "to answer directly and concisely.<|im_end|>\n"
        "<|im_start|>user\n"
        "Cached memory follows.\n"
    )
    history_block = f"{history_text}\n\n" if history_text else ""
    suffix = (
        "\nEnd of cached memory.\n"
        f"{history_block}"
        f"Question: {question}\n"
        "Answer directly with the specific evidence from the video or transcript.<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )

    past_key_values = None
    total_length = 0
    hidden_states = None

    for embeddings in [memory.text_embeds(preamble).to("cpu")]:
        past_key_values, total_length, hidden_states = replay_prefill(
            model=model,
            embeddings=embeddings,
            past_key_values=past_key_values,
            total_length=total_length,
        )

    replay_tokens = 0
    for block in selected_blocks:
        replay_tokens += int(block.embeddings.shape[0])
        past_key_values, total_length, hidden_states = replay_prefill(
            model=model,
            embeddings=block.embeddings,
            past_key_values=past_key_values,
            total_length=total_length,
        )

    past_key_values, total_length, hidden_states = replay_prefill(
        model=model,
        embeddings=memory.text_embeds(suffix).to("cpu"),
        past_key_values=past_key_values,
        total_length=total_length,
    )

    logits = model.lm_head(hidden_states[:, -1:, :])
    output_ids: List[int] = []
    stop_token_ids = generation_stop_token_ids(processor, model)
    first_token_sec: Optional[float] = None

    for _ in range(max_new_tokens):
        token = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        if token in stop_token_ids:
            break
        if first_token_sec is None:
            first_token_sec = time.time() - generation_started
        output_ids.append(token)
        input_ids = torch.tensor([[token]], dtype=torch.long, device=model_device(model))
        attention_mask = torch.ones((1, total_length + 1), dtype=torch.long, device=model_device(model))
        outputs = language_model(model)(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        total_length += 1
        logits = model.lm_head(outputs.last_hidden_state[:, -1:, :])

    answer = processor.tokenizer.decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    if "</think>" in answer:
        answer = answer.split("</think>", 1)[1].strip()
    if answer.startswith("<think>"):
        answer = answer.split("</think>", 1)[-1].replace("<think>", "").strip()
    retrieval_debug["retrieval_query_includes_managed_context"] = bool(retrieval_query)
    retrieval_debug["retrieval_query_chars"] = len(effective_query)
    retrieval_debug["replay_tokens"] = replay_tokens
    retrieval_debug["cache_length_after_prefill"] = total_length
    retrieval_debug["first_token_sec"] = first_token_sec
    retrieval_debug["full_generate_sec"] = time.time() - generation_started
    retrieval_debug["text_prompt_tokens"] = int(total_length - replay_tokens - len(output_ids))
    retrieval_debug["input_memory_tokens"] = int(replay_tokens)
    retrieval_debug["input_total_context_tokens"] = int(total_length - len(output_ids))
    return answer, retrieval_debug


@torch.inference_mode()
def generate_answer_hybrid_kv(
    *,
    processor: Any,
    model: Any,
    memory: Qwen35HybridKVMemory,
    question: str,
    max_new_tokens: int,
    history_text: str = "",
    retrieval_query: Optional[str] = None,
    empty_answer_retry: str = "none",
    empty_answer_retry_max_new_tokens: int = 256,
) -> Tuple[str, Dict[str, Any]]:
    generation_started = time.time()
    effective_query = retrieval_query or question
    video_by_layer, subtitle_by_layer, retrieval_debug = memory.retrieve_hybrid(
        effective_query,
        video_topk=max(0, int(memory.args.replay_retrieve_video_blocks)),
        subtitle_topk=max(0, int(memory.args.replay_retrieve_subtitle_blocks)),
    )
    retrieved_kv, memory_lengths = memory.build_retrieved_kv(video_by_layer, subtitle_by_layer)
    cache = Qwen35ReKVStreamingCache(
        memory.cache_config,
        local_tokens=max(1, int(getattr(memory.args, "replay_local_tokens", 15000))),
    )
    selected_memory_text = format_hybrid_selected_memory_text(
        retrieval_debug,
        max_chars=max(0, int(getattr(memory.args, "hybrid_prompt_selected_text_chars", 3000))),
    )
    history_block = f"{history_text}\n\n" if history_text else ""
    selected_video = int(retrieval_debug.get("num_selected_video") or 0)
    selected_subtitle = int(retrieval_debug.get("num_selected_subtitle") or 0)
    if selected_video and selected_subtitle:
        evidence_name = "video-frame KV memory and transcript KV memory"
        evidence_hint = "selected video-frame and transcript memory blocks"
    elif selected_video:
        evidence_name = "video-frame KV memory"
        evidence_hint = "selected video-frame memory blocks"
    elif selected_subtitle:
        evidence_name = "transcript KV memory"
        evidence_hint = "selected transcript memory blocks"
    else:
        evidence_name = "retrieved KV memory"
        evidence_hint = "selected memory blocks"
    system_text = (
        "You are a video question answering assistant. Answer directly and concisely "
        "from the video evidence available to you."
    )
    memory_hint = ""
    prompt_mode = "original_rekv"
    if bool(getattr(memory.args, "hybrid_prompt_memory_hint", False)):
        memory_hint = (
            f"The {evidence_hint} are available through hidden KV "
            "attention. Use that KV memory as evidence; it is not repeated verbatim in this prompt."
        )
        prompt_mode = "memory_hint"
    if bool(getattr(memory.args, "hybrid_prompt_selected_text", False)):
        memory_hint = (
            "Selected memory summary for debugging; the full selected memory is also available "
            "through hidden KV attention:\n"
            f"{selected_memory_text}"
        )
        prompt_mode = "selected_text"

    user_parts: List[str] = []
    if memory_hint:
        user_parts.append(memory_hint)
    if history_block:
        user_parts.append(history_block.strip())
    user_parts.append(f"Question: {question}")
    user_parts.append("Give the specific answer, not a broad scene description.")
    user_text = "\n\n".join(user_parts)
    prompt_layout = str(getattr(memory.args, "prompt_layout", "chat_template_continuation"))
    if prompt_layout == "chat_template_continuation":
        system_text = rekv_common.SYSTEM_TEXT
    prompt = rekv_common.build_answer_prompt(
        layout=prompt_layout,
        memory=memory,
        processor=processor,
        system_text=system_text,
        user_text=user_text,
        new_chat_builder=build_text_chat_prompt,
    )
    prompt_ids = processor.tokenizer(prompt, add_special_tokens=False).input_ids
    device = model_device(model)
    total_length = len(prompt_ids)
    if prompt_ids:
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones((1, total_length), dtype=torch.long, device=device)
        outputs = language_model(model)(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=cache,
            cache_position=torch.arange(total_length, dtype=torch.long, device=device),
            retrieved_kv=retrieved_kv,
            use_cache=True,
        )
        cache = outputs.past_key_values
        if hasattr(cache, "advance"):
            cache.advance(total_length)
        logits = model.lm_head(outputs.last_hidden_state[:, -1:, :])
    else:
        logits = torch.zeros((1, 1, model.config.text_config.vocab_size), device=device)

    output_ids: List[int] = []
    stop_token_ids = generation_stop_token_ids(processor, model)
    first_token_sec: Optional[float] = None
    empty_answer_retry_used = False
    initial_stop_token_id: Optional[int] = None
    active_max_new_tokens = max_new_tokens

    for step in range(max_new_tokens):
        token = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        if step == 0 and token in stop_token_ids and empty_answer_retry == "native_chat_template":
            initial_stop_token_id = token
            prompt = build_text_chat_prompt(processor, system_text, user_text)
            prompt_ids = processor.tokenizer(prompt, add_special_tokens=False).input_ids
            total_length = len(prompt_ids)
            cache = Qwen35ReKVStreamingCache(
                memory.cache_config,
                local_tokens=max(1, int(getattr(memory.args, "replay_local_tokens", 15000))),
            )
            if prompt_ids:
                input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                attention_mask = torch.ones((1, total_length), dtype=torch.long, device=device)
                outputs = language_model(model)(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    past_key_values=cache,
                    cache_position=torch.arange(total_length, dtype=torch.long, device=device),
                    retrieved_kv=retrieved_kv,
                    use_cache=True,
                )
                cache = outputs.past_key_values
                if hasattr(cache, "advance"):
                    cache.advance(total_length)
                logits = model.lm_head(outputs.last_hidden_state[:, -1:, :])
            token = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            prompt_layout = "native_chat_retry"
            empty_answer_retry_used = True
            active_max_new_tokens = min(max_new_tokens, max(1, int(empty_answer_retry_max_new_tokens)))
        elif step == 0 and token in stop_token_ids and empty_answer_retry == "suppress_first_eos":
            initial_stop_token_id = token
            retry_logits = logits[:, -1, :].clone()
            for stop_token_id in stop_token_ids:
                retry_logits[:, stop_token_id] = torch.finfo(retry_logits.dtype).min
            token = int(torch.argmax(retry_logits, dim=-1).item())
            empty_answer_retry_used = True
        if token in stop_token_ids:
            break
        if first_token_sec is None:
            first_token_sec = time.time() - generation_started
        output_ids.append(token)
        if len(output_ids) >= active_max_new_tokens:
            break
        input_ids = torch.tensor([[token]], dtype=torch.long, device=device)
        attention_mask = torch.ones((1, total_length + 1), dtype=torch.long, device=device)
        outputs = language_model(model)(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=cache,
            cache_position=torch.tensor([total_length], dtype=torch.long, device=device),
            retrieved_kv=retrieved_kv,
            use_cache=True,
        )
        cache = outputs.past_key_values
        if hasattr(cache, "advance"):
            cache.advance(1)
        total_length += 1
        logits = model.lm_head(outputs.last_hidden_state[:, -1:, :])

    answer = processor.tokenizer.decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    if "</think>" in answer:
        answer = answer.split("</think>", 1)[1].strip()
    if answer.startswith("<think>"):
        answer = answer.replace("<think>", "", 1).strip()
    if answer.lower().startswith("answer:"):
        answer = answer.split(":", 1)[1].strip()
    retrieval_debug["retrieval_query_includes_managed_context"] = bool(retrieval_query)
    retrieval_debug["retrieval_query_chars"] = len(effective_query)
    retrieval_debug["selected_memory_prompt_chars"] = len(selected_memory_text) if bool(getattr(memory.args, "hybrid_prompt_selected_text", False)) else 0
    retrieval_debug["prompt_includes_selected_text"] = bool(getattr(memory.args, "hybrid_prompt_selected_text", False))
    retrieval_debug["prompt_includes_memory_hint"] = bool(getattr(memory.args, "hybrid_prompt_memory_hint", False))
    retrieval_debug["prompt_mode"] = prompt_mode
    retrieval_debug["prompt_layout"] = prompt_layout
    retrieval_debug["prompt_uses_chat_template"] = prompt_layout in {"new_chat", "chat_template_continuation", "native_chat_retry"}
    retrieval_debug["retrieved_memory_tokens"] = max(memory_lengths.values()) if memory_lengths else 0
    retrieval_debug["retrieved_memory_tokens_by_layer"] = {str(k): v for k, v in memory_lengths.items()}
    retrieval_debug["current_cache_tokens_after_prompt"] = len(prompt_ids)
    retrieval_debug["current_cache_tokens_after_decode"] = total_length
    retrieval_debug["first_token_sec"] = first_token_sec
    retrieval_debug["full_generate_sec"] = time.time() - generation_started
    retrieval_debug["text_prompt_tokens"] = int(len(prompt_ids))
    retrieval_debug["input_memory_tokens"] = int(max(memory_lengths.values()) if memory_lengths else 0)
    retrieval_debug["input_total_context_tokens"] = int(
        len(prompt_ids) + (max(memory_lengths.values()) if memory_lengths else 0)
    )
    retrieval_debug["empty_answer_retry_mode"] = empty_answer_retry
    retrieval_debug["empty_answer_retry_used"] = empty_answer_retry_used
    retrieval_debug["empty_answer_retry_max_new_tokens"] = int(empty_answer_retry_max_new_tokens)
    retrieval_debug["initial_stop_token_id"] = initial_stop_token_id
    retrieval_debug["offline_memory_tokens_total"] = memory.total_length
    retrieval_debug["offline_video_tokens_total"] = memory.video_total_length
    retrieval_debug["offline_subtitle_tokens_total"] = memory.subtitle_total_length
    retrieval_debug["video_init_tokens"] = memory.video_init_length
    retrieval_debug["subtitle_init_tokens"] = memory.subtitle_init_length
    return answer, retrieval_debug


def run_dialogue(
    *,
    processor: Any,
    model: Any,
    video_path: Path,
    turns: Sequence[Turn],
    video_duration: Optional[float],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    duration = float(video_duration or 0.0)
    history: List[Dict[str, str]] = []
    outputs: List[Dict[str, Any]] = []
    total_generation_sec = 0.0
    replay_memory = Qwen35ReplayMemory(processor, model, args) if args.memory_mode == "replay_cache" else None
    hybrid_memory = Qwen35HybridKVMemory(processor, model, args) if args.memory_mode == "hybrid_kv" else None
    replay_current_time = 0.0
    all_subtitle_segments = load_precomputed_subtitle_segments(video_path, args.precomputed_asr_dir)

    for idx, turn in enumerate(turns, start=1):
        target_time = turn.timestamp
        if target_time is None:
            target_time = duration if duration > 0 else None
        if target_time is not None and duration > 0:
            target_time = min(max(float(target_time), 0.0), duration)

        subtitle_text, subtitle_segments = subtitle_prefix(
            video_path,
            args.precomputed_asr_dir,
            target_time,
            args.subtitle_context_max_chars,
        )
        video_frames = None
        replay_debug: Optional[Dict[str, Any]] = None
        if args.memory_mode == "retrieved":
            retrieved_segments = retrieve_subtitle_segments(
                video_path,
                args.precomputed_asr_dir,
                turn.question,
                target_time,
                args.retrieved_subtitle_lines,
            )
            subtitle_text = format_retrieved_subtitles(retrieved_segments)
            subtitle_segments = len(retrieved_segments)
            video_frames = sample_retrieved_frames(
                video_path,
                target_time,
                retrieved_segments,
                args.retrieved_video_frames,
            )
        turn_wall_started = time.time()
        video_processing_sec = 0.0
        memory_update_sec = 0.0
        stream_interval_sec = 0.0
        if args.memory_mode in ("replay_cache", "hybrid_kv"):
            memory_obj = replay_memory if args.memory_mode == "replay_cache" else hybrid_memory
            assert memory_obj is not None
            add_end = target_time if target_time is not None else duration
            add_end_float = float(add_end or replay_current_time)
            previous_stream_time = float(replay_current_time)
            stream_interval_sec = max(0.0, add_end_float - previous_stream_time)
            memory_started = time.time()
            add_stats = memory_obj.add_segment(
                video_path,
                all_subtitle_segments,
                previous_stream_time,
                add_end_float,
            )
            memory_update_sec = time.time() - memory_started
            replay_current_time = max(replay_current_time, add_end_float)
        else:
            add_stats = None

        active_history = list(history) if args.dialogue_context_mode in {"gt", "self"} else []
        raw_history_text = format_dialogue_history(active_history)
        history_text = raw_history_text
        managed_context_debug: Optional[Dict[str, Any]] = None
        context_management_sec = 0.0
        if (
            args.dialogue_context_mode in {"gt", "self"}
            and args.dialogue_context_manager == "selective"
            and active_history
        ):
            context_started = time.time()
            history_text, managed_context_debug = manage_dialogue_context(
                processor=processor,
                model=model,
                raw_history_text=raw_history_text,
                question=turn.question,
                max_new_tokens=max(1, int(args.dialogue_context_manager_max_new_tokens)),
                max_chars=max(0, int(args.dialogue_context_manager_max_chars)),
            )
            context_management_sec = time.time() - context_started
        elif args.dialogue_context_manager == "selective":
            managed_context_debug = {
                "enabled": True,
                "skipped": "inactive_mode_or_empty_history",
                "raw_history_chars": len(raw_history_text),
                "managed_context_chars": 0,
            }

        retrieval_query = None
        if history_text and bool(getattr(args, "dialogue_context_manager_use_for_retrieval", False)):
            retrieval_query = f"{history_text}\n\nCurrent question: {turn.question}"

        if args.memory_mode not in ("replay_cache", "hybrid_kv"):
            messages = build_turn_messages(
                video_path=video_path,
                question=turn.question,
                target_time=target_time,
                subtitle_text=subtitle_text,
                sample_fps=args.sample_fps,
                max_video_frames=args.max_video_frames,
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
                history=[] if history_text != raw_history_text else active_history,
                video_frames=video_frames,
                managed_context_text=history_text if history_text != raw_history_text else "",
            )
        else:
            messages = []

        start = time.time()
        if args.memory_mode == "replay_cache":
            assert replay_memory is not None
            pred_answer, replay_debug = generate_answer_replay_cache(
                processor=processor,
                model=model,
                memory=replay_memory,
                question=turn.question,
                max_new_tokens=args.max_new_tokens,
                history_text=history_text,
                retrieval_query=retrieval_query,
            )
        elif args.memory_mode == "hybrid_kv":
            assert hybrid_memory is not None
            pred_answer, replay_debug = generate_answer_hybrid_kv(
                processor=processor,
                model=model,
                memory=hybrid_memory,
                question=turn.question,
                max_new_tokens=args.max_new_tokens,
                history_text=history_text,
                retrieval_query=retrieval_query,
                empty_answer_retry=args.empty_answer_retry,
                empty_answer_retry_max_new_tokens=args.empty_answer_retry_max_new_tokens,
            )
        else:
            pred_answer = generate_answer(
                processor=processor,
                model=model,
                messages=messages,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
        generation_sec = time.time() - start
        inference_response_sec = context_management_sec + generation_sec
        total_generation_sec += generation_sec
        answer_first_token_sec = replay_debug.get("first_token_sec") if isinstance(replay_debug, dict) else None
        answer_full_generate_sec = replay_debug.get("full_generate_sec") if isinstance(replay_debug, dict) else None
        answer_text_tokens = replay_debug.get("text_prompt_tokens") if isinstance(replay_debug, dict) else None
        answer_memory_tokens = replay_debug.get("input_memory_tokens") if isinstance(replay_debug, dict) else None
        answer_total_context_tokens = replay_debug.get("input_total_context_tokens") if isinstance(replay_debug, dict) else None

        if args.dialogue_context_mode in {"gt", "self"}:
            context_answer = turn.answer if args.dialogue_context_mode == "gt" else pred_answer
            history.append({"role": "user", "content": turn.question})
            history.append({"role": "assistant", "content": str(context_answer or "")})

        pre_question_compute_sec = video_processing_sec + memory_update_sec
        stream_residual_precompute_sec = max(0.0, pre_question_compute_sec - stream_interval_sec)
        online_response_sec = inference_response_sec + stream_residual_precompute_sec
        stream_residual_parallel_memory_update_sec = max(
            0.0,
            max(float(video_processing_sec), float(memory_update_sec)) - float(stream_interval_sec),
        )
        online_rpd_background_wait_sec = max(
            float(stream_residual_parallel_memory_update_sec),
            float(context_management_sec),
        )
        inference_before_answer_sec = None
        if isinstance(answer_full_generate_sec, (int, float)):
            inference_before_answer_sec = max(
                0.0,
                float(inference_response_sec) - float(context_management_sec) - float(answer_full_generate_sec),
            )
        online_rpd_first_token_sec = None
        serial_first_token_rpd_sec = None
        if isinstance(answer_first_token_sec, (int, float)) and isinstance(inference_before_answer_sec, (int, float)):
            online_rpd_first_token_sec = (
                float(online_rpd_background_wait_sec)
                + float(inference_before_answer_sec)
                + float(answer_first_token_sec)
            )
            serial_first_token_rpd_sec = (
                float(stream_residual_precompute_sec)
                + float(context_management_sec)
                + float(inference_before_answer_sec)
                + float(answer_first_token_sec)
            )
        online_response_parallel_sec = float(online_rpd_background_wait_sec) + max(
            0.0,
            float(inference_response_sec) - float(context_management_sec),
        )

        target_sampled_frame = timestamp_to_sampled_frame(
            target_time,
            duration,
            int(duration * args.sample_fps) if duration > 0 and args.sample_fps > 0 else 0,
            args.sample_fps,
        )
        outputs.append(
            {
                "turn": turn.turn_id or idx,
                "question": turn.question,
                "answer": turn.answer,
                "reference_answer": turn.answer,
                "pred_answer": pred_answer.replace("\n", " "),
                "prediction": pred_answer.replace("\n", " "),
                "timestamp": turn.timestamp,
                "target_time": target_time,
                "target_sampled_frame": target_sampled_frame,
                "subtitle_context_chars": len(subtitle_text),
                "subtitle_segments_visible": subtitle_segments,
                "memory_mode": args.memory_mode,
                "dialogue_context_mode": args.dialogue_context_mode,
                "dialogue_context_manager": args.dialogue_context_manager,
                "dialogue_history_turns": len(active_history) // 2,
                "dialogue_context_raw_chars": len(raw_history_text),
                "dialogue_context_managed_chars": len(history_text),
                "dialogue_context_manager_debug": managed_context_debug,
                "retrieved_video_frames": len(video_frames) if video_frames is not None else None,
                "replay_cache": replay_debug,
                "replay_cache_added": add_stats,
                "generation_sec": generation_sec,
                "answer_generation_sec": generation_sec,
                "answer_first_token_sec": (
                    round(float(answer_first_token_sec), 3)
                    if isinstance(answer_first_token_sec, (int, float))
                    else None
                ),
                "answer_full_generate_sec": (
                    round(float(answer_full_generate_sec), 3)
                    if isinstance(answer_full_generate_sec, (int, float))
                    else round(float(generation_sec), 3)
                ),
                "answer_input_text_tokens": int(answer_text_tokens) if isinstance(answer_text_tokens, (int, float)) else None,
                "answer_input_memory_tokens": int(answer_memory_tokens) if isinstance(answer_memory_tokens, (int, float)) else None,
                "answer_input_total_context_tokens": (
                    int(answer_total_context_tokens)
                    if isinstance(answer_total_context_tokens, (int, float))
                    else None
                ),
                "answer_generation_timing": {
                    "first_token_sec": (
                        round(float(answer_first_token_sec), 3)
                        if isinstance(answer_first_token_sec, (int, float))
                        else None
                    ),
                    "full_generate_sec": (
                        round(float(answer_full_generate_sec), 3)
                        if isinstance(answer_full_generate_sec, (int, float))
                        else round(float(generation_sec), 3)
                    ),
                    "text_token_count": (
                        int(answer_text_tokens) if isinstance(answer_text_tokens, (int, float)) else None
                    ),
                    "memory_token_count": (
                        int(answer_memory_tokens) if isinstance(answer_memory_tokens, (int, float)) else None
                    ),
                    "total_context_tokens": (
                        int(answer_total_context_tokens)
                        if isinstance(answer_total_context_tokens, (int, float))
                        else None
                    ),
                    "streaming_first_token_enabled": True,
                },
                "context_management_sec": context_management_sec,
                "inference_response_sec": inference_response_sec,
                "video_processing_sec": video_processing_sec,
                "memory_update_sec": memory_update_sec,
                "pre_question_compute_sec": pre_question_compute_sec,
                "stream_interval_sec": stream_interval_sec,
                "stream_hidden_precompute_sec": min(pre_question_compute_sec, stream_interval_sec),
                "stream_residual_precompute_sec": stream_residual_precompute_sec,
                "stream_residual_parallel_memory_update_sec": round(
                    float(stream_residual_parallel_memory_update_sec), 3
                ),
                "online_rpd_background_wait_sec": round(float(online_rpd_background_wait_sec), 3),
                "inference_before_answer_sec": (
                    round(float(inference_before_answer_sec), 3)
                    if isinstance(inference_before_answer_sec, (int, float))
                    else None
                ),
                "online_rpd_first_token_sec": (
                    round(float(online_rpd_first_token_sec), 3)
                    if isinstance(online_rpd_first_token_sec, (int, float))
                    else None
                ),
                "serial_first_token_rpd_sec": (
                    round(float(serial_first_token_rpd_sec), 3)
                    if isinstance(serial_first_token_rpd_sec, (int, float))
                    else None
                ),
                "online_response_parallel_sec": round(
                    float(online_response_parallel_sec), 3
                ),
                "online_response_sec": online_response_sec,
                "elapsed_sec": time.time() - turn_wall_started,
                "raw_turn": turn.raw,
            }
        )

    return {
        "video_path": str(video_path),
        "video_duration": duration,
        "sample_fps": args.sample_fps,
        "max_video_frames": args.max_video_frames,
        "subtitle_context_max_chars": args.subtitle_context_max_chars,
        "turn_outputs": outputs,
        "turns": outputs,
        "dialogue_context_mode": args.dialogue_context_mode,
        "dialogue_context_manager": args.dialogue_context_manager,
        "total_generation_sec": total_generation_sec,
        "avg_generation_sec_per_turn": total_generation_sec / len(outputs) if outputs else 0.0,
    }


def main() -> int:
    args = parse_args()
    configure_cache(args.cache_dir)
    hf_logging.set_verbosity_error()

    run_dir = build_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_jsonl = run_dir / "predictions.jsonl"
    skipped_path = run_dir / "skipped.json"
    summary_path = run_dir / "summary.json"
    write_json(
        run_dir / "run_config.json",
        jsonable_args(args)
        | {
            "backend": f"qwen3.5_{args.memory_mode}",
            "cache_env": {
                k: os.environ.get(k)
                for k in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "XDG_CACHE_HOME")
            },
        },
    )

    rows = load_json(args.dataset)
    video_map = load_video_map(args.video_map)
    completed = load_completed(predictions_jsonl) if args.resume else set()
    processor, model = (None, None) if args.dry_run else load_qwen35(args)

    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    processed = 0
    started = time.time()

    iterable = rows[: args.limit] if args.limit is not None else rows
    for index, row in enumerate(tqdm(iterable, desc="qwen35-dialogues")):
        if not should_keep_row(row, args.selection_mode):
            continue
        rid = row_id(row, index)
        if rid in completed:
            continue
        turns = normalize_turns(row)
        video_path = resolve_video_path(row, args.dataset, args.video_root, video_map)
        if not turns:
            skipped.append({"id": rid, "video_id": row.get("video_id"), "reason": "no_turns"})
            continue
        if video_path is None or not video_path.exists():
            item = {"id": rid, "video_id": row.get("video_id"), "reason": "missing_video", "num_turns": len(turns)}
            skipped.append(item)
            if args.dry_run and args.allow_missing_video:
                continue
            continue

        base_record = {
            "id": rid,
            "video_id": row.get("video_id"),
            "num_turns": len(turns),
            "selection_modes": row.get("selection_modes"),
        }
        if args.dry_run:
            result = base_record | {
                "video_path": str(video_path),
                "turns": [turn.__dict__ for turn in turns],
                "dry_run": True,
            }
        else:
            try:
                result = base_record | run_dialogue(
                    processor=processor,
                    model=model,
                    video_path=video_path,
                    turns=turns,
                    video_duration=safe_float(row.get("video_duration") or row.get("duration")),
                    args=args,
                )
            except Exception as exc:
                if args.debug:
                    traceback.print_exc()
                skipped.append({"id": rid, "video_id": row.get("video_id"), "reason": type(exc).__name__, "error": str(exc)})
                continue

        results.append(result)
        processed += 1
        with predictions_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    write_json(run_dir / "predictions.json", results)
    write_json(skipped_path, skipped)
    elapsed = time.time() - started
    summary = {
        "run_dir": str(run_dir),
        "dataset": str(args.dataset),
        "model": "dry-run" if args.dry_run else str(args.model_path),
        "backend": f"qwen3.5_{args.memory_mode}",
        "processed": processed,
        "skipped": len(skipped),
        "elapsed_sec": elapsed,
        "avg_generation_sec_per_turn": avg_generation_time(results),
        "created_at": datetime.now().isoformat(),
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    rekv_common.apply_qwen_patches(sys.modules[__name__])
    raise SystemExit(main())
