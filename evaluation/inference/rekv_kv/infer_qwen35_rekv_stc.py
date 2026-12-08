#!/usr/bin/env python3
"""Qwen3.5 ReKV-STC multi-turn runner with STC fast path.

This runner uses the Qwen3.5 Hybrid-KV/ReKV memory implementation for
multi-turn streaming/retrieval and enables STC on the visual feature extraction
hot path:

- STC-Cacher patches Qwen3.5 ``visual.blocks`` for per-frame selective
  recomputation while sampled frames are encoded.
- STC-Pruner compresses each returned visual frame embedding to
  ``--stc-token-per-frame`` before those embeddings are streamed into the LM KV
  cache.
- ``--replay-block-tokens`` defaults to the same token budget, so compressed
  visual blocks are not padded back to the 196-token slow path.

The retrieved-KV attention mask, per-layer retrieval and the chat-template
continuation prompt come from rekv_common.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from tqdm import tqdm
from transformers import logging as hf_logging

SCRIPT_DIR = Path(__file__).resolve().parent
STC_ROOT = Path(os.environ.get("STREAMMT_STC_ROOT", SCRIPT_DIR.parent / "stc_repo"))
PACKAGE_ROOT = Path(os.environ.get("STREAMMT_PACKAGE_ROOT", SCRIPT_DIR.parents[2]))
REKV_ROOT = Path(os.environ.get("STREAMMT_REKV_ROOT", SCRIPT_DIR.parent / "rekv"))
REKV_MT_DIR = REKV_ROOT / "multiturn_dialogue_inference"

# The Qwen3.5 hybrid-KV implementation imports helpers as
# ``multiturn_dialogue_inference.infer_multiturn_dialogues``. Put ReKV first so
# those imports resolve to the ReKV package, not this STC folder. Keep STC_ROOT
# on sys.path for the native Qwen3.5 STC fast-path integration.
sys.path.insert(0, str(STC_ROOT))
sys.path.insert(0, str(REKV_ROOT))
sys.path.insert(0, str(REKV_MT_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

import rekv_common  # noqa: E402
import infer_qwen35_direct as q35  # noqa: E402

rekv_common.apply_qwen_patches(q35)
from stc import (  # noqa: E402
    GlobalConfig,
    default_config,
    enable_qwen35_stc_fast_path,
    enable_qwen35_stc_pruner,
    reset_qwen35_stc_state,
)

DEFAULT_DATASET = PACKAGE_ROOT / "data" / "streammt_bench.json"
DEFAULT_VIDEO_ROOT = PACKAGE_ROOT / "videos"
DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "work" / "eval" / "predictions"
DEFAULT_CACHE_DIR = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
DEFAULT_PRECOMPUTED_ASR_DIR = PACKAGE_ROOT / "work" / "asr"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen3.5 ReKV-STC style multi-turn dialogue inference.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--video-map", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--model-path", type=Path, default=q35.DEFAULT_QWEN35_MODEL)
    parser.add_argument("--sample-fps", "--sample_fps", dest="sample_fps", type=float, default=0.5)
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=401408)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument(
        "--empty-answer-retry",
        choices=("none", "suppress_first_eos", "native_chat_template"),
        default="none",
        help=(
            "Keep the first greedy decode unchanged. If it produces an empty answer, "
            "optionally retry once by suppressing EOS at the first retry token or by "
            "re-prefilling with the model's native chat template."
        ),
    )
    parser.add_argument(
        "--empty-answer-retry-max-new-tokens",
        type=int,
        default=256,
        help="Generation cap used only after an empty first decode triggers a retry.",
    )

    # STC fast-path parameters.  These match the STC LLaVA runner defaults.
    parser.add_argument(
        "--stc-mode",
        choices=("rekv", "rekv_stc"),
        default=os.environ.get("STC_MODE", "rekv_stc"),
        help="rekv disables STC for ablation; rekv_stc enables Qwen3.5 STC-Cacher and STC-Pruner.",
    )
    parser.add_argument("--stc-token-per-frame", type=int, default=int(os.environ.get("STC_TOKEN_PER_FRAME", "64")))
    parser.add_argument("--stc-update-token-ratio", type=float, default=float(os.environ.get("STC_UPDATE_TOKEN_RATIO", "0.25")))
    parser.add_argument("--stc-cache-interval", type=int, default=int(os.environ.get("STC_CACHE_INTERVAL", "2")))
    parser.add_argument(
        "--stc-cacher-mode",
        choices=("none", "qwen35_selective"),
        default=os.environ.get("STC_CACHER_MODE", "qwen35_selective"),
        help=(
            "Qwen3.5 alignment mode. qwen35_selective applies packed STC-Cacher inside Qwen3.5 visual blocks plus STC-Pruner; "
            "none is an explicit ablation that keeps native batched visual encoding and applies STC-Pruner only."
        ),
    )

    # Qwen35HybridKVMemory/ReKV retrieval parameters.
    parser.add_argument("--memory-mode", choices=("hybrid_kv",), default="hybrid_kv")
    parser.add_argument("--replay-max-new-video-blocks-per-turn", type=int, default=0)
    parser.add_argument("--replay-encode-batch-size", type=int, default=16)
    parser.add_argument("--replay-block-tokens", type=int, default=None, help="Visual/text block size for ReKV memory; defaults to --stc-token-per-frame in rekv_stc mode, else 196.")
    parser.add_argument("--replay-local-tokens", type=int, default=15000)
    parser.add_argument("--replay-retrieve-video-blocks", type=int, default=64)
    parser.add_argument("--replay-retrieve-subtitle-blocks", type=int, default=8)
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
    parser.add_argument("--hybrid-prompt-selected-text", action="store_true")
    parser.add_argument("--hybrid-prompt-memory-hint", action="store_true")
    parser.add_argument("--hybrid-new-chat-prompt", action="store_true")
    parser.add_argument("--hybrid-prompt-selected-text-chars", type=int, default=3000)

    # ASR/subtitle memory and prior dialogue context.
    parser.add_argument("--precomputed-asr-dir", type=Path, default=DEFAULT_PRECOMPUTED_ASR_DIR)
    parser.add_argument("--disable-subtitle-memory", action="store_true", help="Only stream visual KV blocks; do not stream ASR subtitle KV blocks.")
    parser.add_argument("--dialogue-context-mode", choices=("none", "gt", "self"), default="gt")
    parser.add_argument("--dialogue-context-manager", choices=("none", "selective"), default="selective")
    parser.add_argument("--dialogue-context-manager-max-new-tokens", type=int, default=512)
    parser.add_argument("--dialogue-context-manager-max-chars", type=int, default=1200)
    parser.add_argument("--dialogue-context-manager-use-for-retrieval", action="store_true")

    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--selection-mode", choices=("by_reward", "by_combined"), default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-missing-video", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.replay_block_tokens is None:
        args.replay_block_tokens = int(args.stc_token_per_frame) if args.stc_mode == "rekv_stc" else 196
    return args


def configure_cache(cache_dir: Path) -> None:
    cache_dir = cache_dir.resolve()
    os.environ.setdefault("HF_HOME", str(cache_dir / "huggingface"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_dir / "huggingface" / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_dir / "huggingface" / "transformers"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))
    os.environ.setdefault("PIP_CACHE_DIR", str(cache_dir / "pip"))


def configure_stc(args: argparse.Namespace) -> None:
    if args.stc_mode == "rekv":
        os.environ["STC_PATCH_VISION"] = "0"
        os.environ["STC_TOKEN_PER_FRAME"] = str(args.replay_block_tokens or 196)
        os.environ["STC_UPDATE_TOKEN_RATIO"] = "1.0"
    else:
        os.environ["STC_PATCH_VISION"] = "1" if args.stc_cacher_mode == "qwen35_selective" else "0"
        os.environ["STC_TOKEN_PER_FRAME"] = str(args.stc_token_per_frame)
        os.environ["STC_UPDATE_TOKEN_RATIO"] = str(args.stc_update_token_ratio)
    os.environ["STC_CACHE_INTERVAL"] = str(args.stc_cache_interval)
    os.environ["STC_CACHER_MODE"] = str(args.stc_cacher_mode)
    os.environ.setdefault("STC_QWEN35_VISION_ATTN", "auto")
    GlobalConfig.initialize_from_env()


def build_run_dir(args: argparse.Namespace) -> Path:
    run_name = args.run_name or datetime.now().strftime("qwen35_rekv_stc_%Y%m%d_%H%M%S")
    return args.output_root / run_name


def jsonable_args(args: argparse.Namespace) -> Dict[str, Any]:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def generation_stop_token_ids(processor: Any, model: Any) -> set[int]:
    """Return all native EOS ids, including Qwen chat's ``<|im_end|>``."""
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


def should_keep_row(row: Dict[str, Any], selection_mode: Optional[str]) -> bool:
    if not selection_mode:
        return True
    modes = row.get("selection_modes")
    if isinstance(modes, list):
        return selection_mode in modes
    return row.get("selection_source") == selection_mode


def iter_turn_outputs(results: Sequence[Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
    for item in results:
        for turn in item.get("turn_outputs", []) or []:
            if isinstance(turn, dict):
                yield turn


def avg_turn_metric(results: Sequence[Dict[str, Any]], key: str) -> Optional[float]:
    values = [q35.safe_float(turn.get(key)) for turn in iter_turn_outputs(results)]
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def avg_generation_time(results: Sequence[Dict[str, Any]]) -> float:
    value = avg_turn_metric(results, "generation_sec")
    return 0.0 if value is None else float(value)


def timing_summary(results: Sequence[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    keys = (
        "elapsed_sec",
        "online_response_sec",
        "inference_response_sec",
        "answer_first_token_sec",
        "answer_full_generate_sec",
        "online_rpd_first_token_sec",
        "serial_first_token_rpd_sec",
        "online_response_parallel_sec",
        "context_management_sec",
        "video_processing_sec",
        "memory_update_sec",
        "online_rpd_background_wait_sec",
        "stream_residual_precompute_sec",
        "stream_residual_parallel_memory_update_sec",
        "answer_input_text_tokens",
        "answer_input_memory_tokens",
        "answer_input_total_context_tokens",
    )
    return {f"avg_{key}": avg_turn_metric(results, key) for key in keys}


@torch.inference_mode()
def generate_answer_hybrid_kv_timed(
    *,
    processor: Any,
    model: Any,
    memory: q35.Qwen35HybridKVMemory,
    question: str,
    max_new_tokens: int,
    history_text: str = "",
    retrieval_query: Optional[str] = None,
    empty_answer_retry: str = "none",
    empty_answer_retry_max_new_tokens: int = 256,
) -> Tuple[str, Dict[str, Any]]:
    started_at = time.time()
    effective_query = retrieval_query or question
    video_by_layer, subtitle_by_layer, retrieval_debug = memory.retrieve_hybrid(
        effective_query,
        video_topk=max(0, int(memory.args.replay_retrieve_video_blocks)),
        subtitle_topk=max(0, int(memory.args.replay_retrieve_subtitle_blocks)),
    )
    retrieved_kv, memory_lengths = memory.build_retrieved_kv(video_by_layer, subtitle_by_layer)
    cache = q35.Qwen35ReKVStreamingCache(
        memory.cache_config,
        local_tokens=max(1, int(getattr(memory.args, "replay_local_tokens", 15000))),
    )
    selected_memory_text = q35.format_hybrid_selected_memory_text(
        retrieval_debug,
        max_chars=max(0, int(getattr(memory.args, "hybrid_prompt_selected_text_chars", 3000))),
    )
    history_block = f"{history_text}\n\n" if history_text else ""
    selected_video = int(retrieval_debug.get("num_selected_video") or 0)
    selected_subtitle = int(retrieval_debug.get("num_selected_subtitle") or 0)
    if selected_video and selected_subtitle:
        evidence_hint = "selected video-frame and transcript memory blocks"
    elif selected_video:
        evidence_hint = "selected video-frame memory blocks"
    elif selected_subtitle:
        evidence_hint = "selected transcript memory blocks"
    else:
        evidence_hint = "selected memory blocks"

    system_text = "You are a video question answering assistant. Answer directly and concisely from the video evidence available to you."
    memory_hint = ""
    prompt_mode = "original_rekv"
    if bool(getattr(memory.args, "hybrid_prompt_memory_hint", False)):
        memory_hint = (
            f"The {evidence_hint} are available through hidden KV attention. "
            "Use that KV memory as evidence; it is not repeated verbatim in this prompt."
        )
        prompt_mode = "memory_hint"
    if bool(getattr(memory.args, "hybrid_prompt_selected_text", False)):
        memory_hint = (
            "Selected memory summary for debugging; the full selected memory is also available through hidden KV attention:\n"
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
        new_chat_builder=q35.build_text_chat_prompt,
    )

    prompt_ids = processor.tokenizer(prompt, add_special_tokens=False).input_ids
    device = q35.model_device(model)
    total_length = len(prompt_ids)
    if prompt_ids:
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones((1, total_length), dtype=torch.long, device=device)
        outputs = q35.language_model(model)(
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
    first_token_sec: Optional[float] = None
    stop_token_ids = generation_stop_token_ids(processor, model)
    empty_answer_retry_used = False
    initial_stop_token_id: Optional[int] = None
    active_max_new_tokens = max_new_tokens

    for step in range(max_new_tokens):
        token = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        # Plain greedy decode. Only if its very first token is
        # EOS, retry that token selection with EOS masked. The prompt/cache are
        # unchanged and no generated token has entered the cache yet.
        if step == 0 and token in stop_token_ids and empty_answer_retry == "native_chat_template":
            initial_stop_token_id = token
            prompt = q35.build_text_chat_prompt(processor, system_text, user_text)
            prompt_ids = processor.tokenizer(prompt, add_special_tokens=False).input_ids
            total_length = len(prompt_ids)
            cache = q35.Qwen35ReKVStreamingCache(
                memory.cache_config,
                local_tokens=max(1, int(getattr(memory.args, "replay_local_tokens", 15000))),
            )
            if prompt_ids:
                input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                attention_mask = torch.ones((1, total_length), dtype=torch.long, device=device)
                outputs = q35.language_model(model)(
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
            token = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            prompt_layout = "native_chat_retry"
            empty_answer_retry_used = True
            active_max_new_tokens = min(
                max_new_tokens,
                max(1, int(empty_answer_retry_max_new_tokens)),
            )
        elif (
            step == 0
            and token in stop_token_ids
            and empty_answer_retry == "suppress_first_eos"
        ):
            initial_stop_token_id = token
            retry_logits = logits[:, -1, :].clone()
            for stop_token_id in stop_token_ids:
                retry_logits[:, stop_token_id] = torch.finfo(retry_logits.dtype).min
            token = int(torch.argmax(retry_logits, dim=-1).item())
            empty_answer_retry_used = True
        if token in stop_token_ids:
            break
        output_ids.append(token)
        if first_token_sec is None:
            first_token_sec = time.time() - started_at
        if len(output_ids) >= active_max_new_tokens:
            break
        input_ids = torch.tensor([[token]], dtype=torch.long, device=device)
        attention_mask = torch.ones((1, total_length + 1), dtype=torch.long, device=device)
        outputs = q35.language_model(model)(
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
    retrieval_debug["offline_memory_tokens_total"] = memory.total_length
    retrieval_debug["offline_video_tokens_total"] = memory.video_total_length
    retrieval_debug["offline_subtitle_tokens_total"] = memory.subtitle_total_length
    retrieval_debug["video_init_tokens"] = memory.video_init_length
    retrieval_debug["subtitle_init_tokens"] = memory.subtitle_init_length
    input_text_tokens = len(prompt_ids)
    input_memory_tokens = int(retrieval_debug["retrieved_memory_tokens"])
    retrieval_debug["first_token_sec"] = first_token_sec
    retrieval_debug["full_generate_sec"] = time.time() - started_at
    retrieval_debug["num_generated_tokens"] = len(output_ids)
    retrieval_debug["answer_input_text_tokens"] = input_text_tokens
    retrieval_debug["answer_input_memory_tokens"] = input_memory_tokens
    retrieval_debug["answer_input_total_context_tokens"] = input_text_tokens + input_memory_tokens
    retrieval_debug["answer_generation_timing"] = {
        "first_token_sec": first_token_sec,
        "full_generate_sec": retrieval_debug["full_generate_sec"],
        "num_generated_tokens": len(output_ids),
        "input_text_tokens": input_text_tokens,
        "input_memory_tokens": input_memory_tokens,
        "input_total_context_tokens": input_text_tokens + input_memory_tokens,
    }
    retrieval_debug["empty_answer_retry_mode"] = empty_answer_retry
    retrieval_debug["empty_answer_retry_used"] = empty_answer_retry_used
    retrieval_debug["empty_answer_retry_max_new_tokens"] = int(empty_answer_retry_max_new_tokens)
    retrieval_debug["active_max_new_tokens"] = int(active_max_new_tokens)
    retrieval_debug["initial_stop_token_id"] = initial_stop_token_id
    return answer, retrieval_debug


def run_dialogue(
    *,
    processor: Any,
    model: Any,
    video_path: Path,
    turns: Sequence[q35.Turn],
    video_duration: Optional[float],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    duration = float(video_duration or 0.0)
    history: List[Dict[str, str]] = []
    outputs: List[Dict[str, Any]] = []
    total_generation_sec = 0.0
    total_elapsed_sec = 0.0
    total_memory_update_sec = 0.0
    reset_qwen35_stc_state(model)
    hybrid_memory = q35.Qwen35HybridKVMemory(processor, model, args)
    replay_current_time = 0.0
    subtitle_segments = [] if args.disable_subtitle_memory else q35.load_precomputed_subtitle_segments(video_path, args.precomputed_asr_dir)

    for idx, turn in enumerate(turns, start=1):
        turn_started = time.time()
        target_time = turn.timestamp
        if target_time is None:
            target_time = duration if duration > 0 else None
        if target_time is not None and duration > 0:
            target_time = min(max(float(target_time), 0.0), duration)

        add_end = float(target_time if target_time is not None else duration or replay_current_time)
        previous_stream_time = float(replay_current_time)
        stream_interval_sec = max(0.0, add_end - previous_stream_time)
        memory_started = time.time()
        add_stats = hybrid_memory.add_segment(video_path, subtitle_segments, previous_stream_time, add_end)
        memory_update_sec = time.time() - memory_started
        replay_current_time = max(replay_current_time, add_end)
        video_processing_sec = memory_update_sec

        active_history = list(history) if args.dialogue_context_mode in {"gt", "self"} else []
        raw_history_text = q35.format_dialogue_history(active_history)
        history_text = raw_history_text
        managed_context_debug: Optional[Dict[str, Any]] = None
        context_management_sec = 0.0
        if args.dialogue_context_mode in {"gt", "self"} and args.dialogue_context_manager == "selective" and active_history:
            context_started = time.time()
            history_text, managed_context_debug = q35.manage_dialogue_context(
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

        generation_started = time.time()
        pred_answer, replay_debug = generate_answer_hybrid_kv_timed(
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
        generation_sec = time.time() - generation_started
        first_token_sec = q35.safe_float(replay_debug.get("first_token_sec"))
        answer_full_generate_sec = q35.safe_float(replay_debug.get("full_generate_sec"))
        answer_generation_timing = replay_debug.get("answer_generation_timing")
        answer_input_text_tokens = replay_debug.get("answer_input_text_tokens")
        answer_input_memory_tokens = replay_debug.get("answer_input_memory_tokens")
        answer_input_total_context_tokens = replay_debug.get("answer_input_total_context_tokens")
        inference_response_sec = context_management_sec + generation_sec
        pre_question_compute_sec = memory_update_sec
        stream_residual_precompute_sec = max(0.0, pre_question_compute_sec - stream_interval_sec)
        online_response_sec = inference_response_sec + stream_residual_precompute_sec
        online_rpd_first_token_sec = (
            context_management_sec + first_token_sec + stream_residual_precompute_sec
            if first_token_sec is not None
            else None
        )
        serial_first_token_rpd_sec = video_processing_sec + first_token_sec if first_token_sec is not None else None
        elapsed_sec = time.time() - turn_started
        total_generation_sec += generation_sec
        total_elapsed_sec += elapsed_sec
        total_memory_update_sec += memory_update_sec

        if args.dialogue_context_mode in {"gt", "self"}:
            context_answer = turn.answer if args.dialogue_context_mode == "gt" else pred_answer
            history.append({"role": "user", "content": turn.question})
            history.append({"role": "assistant", "content": str(context_answer or "")})

        target_sampled_frame = q35.timestamp_to_sampled_frame(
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
                "memory_mode": "qwen35_hybrid_kv_rekv_stc_pruner_only" if args.stc_cacher_mode == "none" else "qwen35_hybrid_kv_rekv_stc_fastpath",
                "dialogue_context_mode": args.dialogue_context_mode,
                "dialogue_context_manager": args.dialogue_context_manager,
                "dialogue_history_turns": len(active_history) // 2,
                "dialogue_context_raw_chars": len(raw_history_text),
                "dialogue_context_managed_chars": len(history_text),
                "dialogue_context_manager_debug": managed_context_debug,
                "replay_cache": replay_debug,
                "replay_cache_added": add_stats,
                "generation_sec": generation_sec,
                "answer_generation_sec": generation_sec,
                "answer_full_generate_sec": answer_full_generate_sec,
                "answer_generation_timing": answer_generation_timing,
                "answer_input_text_tokens": answer_input_text_tokens,
                "answer_input_memory_tokens": answer_input_memory_tokens,
                "answer_input_total_context_tokens": answer_input_total_context_tokens,
                "elapsed_sec": elapsed_sec,
                "online_response_sec": online_response_sec,
                "inference_response_sec": inference_response_sec,
                "answer_first_token_sec": first_token_sec,
                "online_rpd_first_token_sec": online_rpd_first_token_sec,
                "serial_first_token_rpd_sec": serial_first_token_rpd_sec,
                "online_response_parallel_sec": inference_response_sec,
                "answer_num_generated_tokens": replay_debug.get("num_generated_tokens"),
                "context_management_sec": context_management_sec,
                "video_processing_sec": video_processing_sec,
                "memory_update_sec": memory_update_sec,
                "pre_question_compute_sec": pre_question_compute_sec,
                "stream_interval_sec": stream_interval_sec,
                "stream_hidden_precompute_sec": min(pre_question_compute_sec, stream_interval_sec),
                "stream_residual_precompute_sec": stream_residual_precompute_sec,
                "stream_residual_parallel_memory_update_sec": memory_update_sec,
                "raw_turn": turn.raw,
            }
        )

    return {
        "video_path": str(video_path),
        "video_duration": duration,
        "sample_fps": args.sample_fps,
        "subtitle_kv_enabled": not args.disable_subtitle_memory,
        "subtitle_num_segments": len(subtitle_segments),
        "turn_outputs": outputs,
        "turns": outputs,
        "dialogue_context_mode": args.dialogue_context_mode,
        "dialogue_context_manager": args.dialogue_context_manager,
        "total_generation_sec": total_generation_sec,
        "total_elapsed_sec": total_elapsed_sec,
        "total_memory_update_sec": total_memory_update_sec,
        "avg_generation_sec_per_turn": total_generation_sec / len(outputs) if outputs else 0.0,
        "avg_elapsed_sec_per_turn": total_elapsed_sec / len(outputs) if outputs else 0.0,
        "avg_memory_update_sec_per_turn": total_memory_update_sec / len(outputs) if outputs else 0.0,
    }


def main() -> int:
    args = parse_args()
    configure_cache(args.cache_dir)
    configure_stc(args)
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
            "backend": "qwen3.5_hybrid_kv_rekv_stc_pruner_only" if args.stc_cacher_mode == "none" else "qwen3.5_hybrid_kv_rekv_stc_fastpath",
            "implementation_source": str(REKV_MT_DIR / "infer_qwen35_direct.py"),
            "stc_fast_path": {
                "token_pruner": args.stc_mode == "rekv_stc",
                "token_cacher": args.stc_mode == "rekv_stc" and args.stc_cacher_mode == "qwen35_selective",
                "qwen35_stc_cacher_mode": args.stc_cacher_mode,
                "feature_extraction_scoped": True,
                "replay_block_tokens": args.replay_block_tokens,
            },
            "stc_env": {
                key: os.environ.get(key)
                for key in ("STC_PATCH_VISION", "STC_TOKEN_PER_FRAME", "STC_UPDATE_TOKEN_RATIO", "STC_CACHE_INTERVAL", "STC_CACHER_MODE", "STC_QWEN35_VISION_ATTN")
            },
            "stc_config": default_config().to_dict(),
            "cache_env": {
                key: os.environ.get(key)
                for key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "XDG_CACHE_HOME")
            },
        },
    )

    rows = q35.load_json(args.dataset)
    video_map = q35.load_video_map(args.video_map)
    completed = q35.load_completed(predictions_jsonl) if args.resume else set()
    if args.dry_run:
        processor, model = None, None
    else:
        processor, model = q35.load_qwen35(args)
        if args.stc_mode == "rekv_stc":
            if args.stc_cacher_mode == "qwen35_selective":
                enable_qwen35_stc_fast_path(model)
            else:
                enable_qwen35_stc_pruner(model)

    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    processed = 0
    started = time.time()

    iterable = rows[: args.limit] if args.limit is not None else rows
    for index, row in enumerate(tqdm(iterable, desc="qwen35-rekv-stc-dialogues")):
        if not should_keep_row(row, args.selection_mode):
            continue
        rid = q35.row_id(row, index)
        if rid in completed:
            continue
        turns = q35.normalize_turns(row)
        video_path = q35.resolve_video_path(row, args.dataset, args.video_root, video_map)
        if not turns:
            skipped.append({"id": rid, "video_id": row.get("video_id"), "reason": "no_turns"})
            continue
        if video_path is None or not video_path.exists():
            item = {"id": rid, "video_id": row.get("video_id"), "reason": "missing_video", "num_turns": len(turns)}
            skipped.append(item)
            if args.dry_run and args.allow_missing_video:
                continue
            if args.dry_run:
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
                    video_duration=q35.safe_float(row.get("video_duration") or row.get("duration")),
                    args=args,
                )
            except Exception as exc:
                if args.debug:
                    traceback.print_exc()
                skipped.append({"id": rid, "video_id": row.get("video_id"), "reason": type(exc).__name__, "error": str(exc)})
                continue

        results.append(result)
        processed += 1
        with predictions_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")

    write_json(run_dir / "predictions.json", results)
    write_json(skipped_path, skipped)
    elapsed = time.time() - started
    turn_count = sum(len(item.get("turn_outputs", []) or []) for item in results)
    summary = {
        "run_dir": str(run_dir),
        "dataset": str(args.dataset),
        "model": "dry-run" if args.dry_run else str(args.model_path),
        "backend": "qwen3.5_hybrid_kv_rekv_stc_pruner_only" if args.stc_cacher_mode == "none" else "qwen3.5_hybrid_kv_rekv_stc_fastpath",
        "processed": processed,
        "skipped": len(skipped),
        "num_dialogues": processed,
        "num_turns": turn_count,
        "elapsed_sec": elapsed,
        "avg_generation_sec_per_turn": avg_generation_time(results),
        "timing": timing_summary(results),
        "created_at": datetime.now().isoformat(),
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
