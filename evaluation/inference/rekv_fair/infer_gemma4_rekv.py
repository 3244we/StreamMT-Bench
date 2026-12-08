#!/usr/bin/env python3
"""Gemma4 Transformers runner for ReKV-style multi-turn dialogue experiments.

This is a Gemma-native counterpart to the Qwen3.5 ReKV runner:
- stream video prefixes incrementally up to each question timestamp;
- store visual/audio memory blocks on CPU;
- retrieve top memory blocks for the current question;
- inject selected Gemma4 multimodal embeddings into the answer prompt;
- record first-token latency and actual input context token counts.
"""

from __future__ import annotations

import argparse
import json
import re
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from decord import VideoReader, cpu
from PIL import Image
from tqdm import tqdm
from transformers import logging as hf_logging

SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = Path(os.environ.get("STREAMMT_PACKAGE_ROOT", SCRIPT_DIR.parents[2]))
REKV_ROOT = Path(os.environ.get("STREAMMT_REKV_ROOT", SCRIPT_DIR.parent / "rekv"))
STREAMCHAT_ROOT = Path(os.environ.get("STREAMMT_STREAMCHAT_ROOT", SCRIPT_DIR.parent / "streamchat"))
sys.path[:0] = [str(REKV_ROOT), str(STREAMCHAT_ROOT)]

from multiturn_dialogue_inference.infer_multiturn_dialogues import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_PRECOMPUTED_ASR_DIR,
    Turn,
    avg_generation_time,
    build_run_dir,
    configure_cache,
    load_completed,
    load_json,
    load_video_map,
    normalize_turns,
    resolve_video_path,
    row_id,
    safe_float,
    should_keep_row,
    timestamp_to_sampled_frame,
    write_json,
)
from model_backends import Gemma4OmniTFAdapter  # noqa: E402


DEFAULT_GEMMA4_MODEL = "google/gemma-4-12B-it"
DEFAULT_DATASET = PACKAGE_ROOT / "data" / "streammt_bench.json"
DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "work" / "eval" / "predictions"


@dataclass
class GemmaMemoryBlock:
    block_id: int
    start: float
    end: float
    embeddings: torch.Tensor
    modalities: List[Dict[str, int]]
    retrieval_vector: torch.Tensor
    retrieval_text: str
    has_audio: bool


def get_ffmpeg_binary() -> str:
    path_binary = shutil.which("ffmpeg")
    if path_binary:
        return path_binary
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def resolve_audio_source_for_clip(video_path: Path) -> Path:
    """Return a separate audio file when the video container is known to be silent."""
    if os.environ.get("STREAMCHAT_DISABLE_AUDIO_SOURCE_FALLBACK") == "1":
        return video_path

    video_path = Path(video_path)
    candidates: List[Path] = []
    explicit_roots = os.environ.get("STREAMCHAT_AUDIO_FALLBACK_ROOTS", "")
    for root in [part for part in explicit_roots.split(":") if part.strip()]:
        for stem in (video_path.stem, video_path.stem.split("_")[0]):
            for suffix in (".wav", ".flac", ".mp3", ".m4a", ".aac"):
                candidates.append(Path(root).expanduser() / f"{stem}{suffix}")

    if "AMI_Corpus/videos" in str(video_path):
        meeting_id = video_path.stem.split("_")[0]
        ami_root = Path(os.environ.get("STREAMCHAT_AMI_AUDIO_ROOT", "AMI_Corpus/audio")).expanduser()
        candidates.append(ami_root / f"{meeting_id}.wav")

    for candidate in candidates:
        if candidate.exists() and candidate.stat().st_size > 0:
            reported = getattr(resolve_audio_source_for_clip, "_reported", set())
            key = (str(video_path), str(candidate))
            if key not in reported:
                print(f"[Gemma4ReKV][audio_memory] using fallback audio {candidate} for {video_path}")
                reported.add(key)
                resolve_audio_source_for_clip._reported = reported
            return candidate
    return video_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Gemma4 ReKV-style memory on multi-turn dialogue data.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--video-root", type=Path, default=None)
    parser.add_argument("--video-map", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_GEMMA4_MODEL)
    parser.add_argument("--sample-fps", type=float, default=0.1)
    parser.add_argument("--max-new-video-blocks-per-turn", type=int, default=64)
    parser.add_argument("--retrieve-memory-blocks", type=int, default=15)
    parser.add_argument("--retrieve-chunk-size", type=int, default=1)
    parser.add_argument("--visual-block-tokens", type=int, default=256)
    parser.add_argument("--audio-tokens-per-block", type=int, default=2)
    parser.add_argument("--audio-window-sec", type=float, default=6.0)
    parser.add_argument("--audio-cache-dir", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument(
        "--dialogue-context-mode",
        choices=("none", "gt", "self"),
        default="self",
        help="Prior QA context mode. self uses generated answers.",
    )
    parser.add_argument(
        "--dialogue-context-manager",
        choices=("none", "selective"),
        default="selective",
    )
    parser.add_argument("--dialogue-context-manager-max-new-tokens", type=int, default=512)
    parser.add_argument("--dialogue-context-manager-max-chars", type=int, default=1200)
    parser.add_argument("--dialogue-context-manager-use-for-retrieval", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--selection-mode", choices=("by_reward", "by_combined"), default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-missing-video", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def text_token_count(processor: Any, text: str) -> int:
    tokenizer = getattr(processor, "tokenizer", processor)
    return int(len(tokenizer(str(text or ""), add_special_tokens=False).input_ids))


def normalize_vector(embeddings: torch.Tensor) -> torch.Tensor:
    if embeddings.ndim == 3:
        embeddings = embeddings.reshape(-1, embeddings.shape[-1])
    vec = embeddings.detach().float().mean(dim=0)
    denom = torch.linalg.norm(vec).clamp_min(1e-6)
    return (vec / denom).cpu()


def resize_token_span(embeddings: torch.Tensor, target_tokens: int) -> torch.Tensor:
    embeddings = embeddings.detach()
    if embeddings.ndim == 3:
        embeddings = embeddings.reshape(-1, embeddings.shape[-1])
    target_tokens = int(target_tokens)
    if target_tokens <= 0:
        return embeddings[:0].cpu()
    length = int(embeddings.shape[0])
    if length == target_tokens:
        return embeddings.cpu()
    if length > target_tokens:
        pooled = torch.nn.functional.adaptive_avg_pool1d(
            embeddings.T.unsqueeze(0).float(),
            target_tokens,
        )[0].T
        return pooled.to(dtype=embeddings.dtype).cpu()
    if length <= 0:
        pad = torch.zeros((target_tokens, embeddings.shape[-1]), dtype=embeddings.dtype)
        return pad.cpu()
    pad = embeddings[-1:].expand(target_tokens - length, -1)
    return torch.cat([embeddings, pad], dim=0).cpu()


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
    return "" if len(lines) == 1 else "\n".join(lines)


def normalize_managed_dialogue_context(text: str, max_chars: int) -> str:
    cleaned = str(text or "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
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
    adapter: Gemma4OmniTFAdapter,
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
    timing: Dict[str, Any] = {}
    generated = adapter.generate_answer(
        prompt,
        model,
        processor,
        None,
        temperature=0.0,
        top_p=None,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        generation_timing=timing,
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
        "generation_timing": timing,
    }


class Gemma4ReKVMemory:
    def __init__(
        self,
        *,
        adapter: Gemma4OmniTFAdapter,
        processor: Any,
        model: Any,
        args: argparse.Namespace,
        audio_cache_dir: Path,
    ) -> None:
        self.adapter = adapter
        self.processor = processor
        self.model = model
        self.args = args
        self.audio_cache_dir = audio_cache_dir
        self.blocks: List[GemmaMemoryBlock] = []
        self.audio_failures = 0

    def text_embeds(self, text: str) -> torch.Tensor:
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        ids = tokenizer(str(text or ""), add_special_tokens=False, return_tensors="pt").input_ids
        ids = ids.to(model_device(self.model))
        with torch.inference_mode():
            embeds = self.model.get_input_embeddings()(ids)[0]
        return embeds.detach().cpu()

    def _extract_audio_clip(self, video_path: Path, start: float, end: float, tag: str) -> Optional[Path]:
        if end <= start:
            return None
        self.audio_cache_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in tag)[:100]
        out = self.audio_cache_dir / f"{safe}_{start:.2f}_{end:.2f}.wav"
        if out.exists() and out.stat().st_size > 44:
            return out
        source_path = resolve_audio_source_for_clip(video_path)
        cmd = [
            get_ffmpeg_binary(),
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-ss",
            f"{max(0.0, start):.3f}",
            "-t",
            f"{max(0.1, end - start):.3f}",
            "-i",
            str(source_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(out),
        ]
        try:
            result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False, text=True)
        except Exception:
            self.audio_failures += 1
            return None
        if result.returncode != 0 or not out.exists() or out.stat().st_size <= 44:
            self.audio_failures += 1
            try:
                out.unlink(missing_ok=True)
            except Exception:
                pass
            return None
        return out

    def _encode_audio_near(self, video_path: Path, timestamp: float, tag: str) -> Optional[torch.Tensor]:
        half = max(0.1, float(self.args.audio_window_sec) / 2.0)
        audio_path = self._extract_audio_clip(video_path, max(0.0, timestamp - half), timestamp + half, tag)
        if audio_path is None:
            return None
        try:
            audio = self.adapter.encode_audio_file(audio_path, self.processor, self.model, str(model_device(self.model)))
        except Exception:
            self.audio_failures += 1
            return None
        if audio is None or audio.numel() == 0:
            return None
        return resize_token_span(audio, int(self.args.audio_tokens_per_block))

    def add_video_audio_blocks(self, video_path: Path, frames: Sequence[Image.Image], timestamps: Sequence[float], tag: str) -> int:
        if not frames:
            return 0
        visual_features = self.adapter.encode_frames(frames, self.processor, self.model, str(model_device(self.model)))
        added = 0
        for idx, (visual_raw, timestamp) in enumerate(zip(visual_features, timestamps)):
            visual = resize_token_span(visual_raw, int(self.args.visual_block_tokens))
            parts = [visual]
            modalities = [{"modality": "video", "length": int(visual.shape[0])}]
            audio = self._encode_audio_near(video_path, float(timestamp), f"{tag}_block{idx:04d}")
            has_audio = audio is not None and audio.numel() > 0
            if has_audio:
                assert audio is not None
                parts.append(audio)
                modalities.append({"modality": "audio", "length": int(audio.shape[0])})
            embeddings = torch.cat(parts, dim=0).detach().cpu()
            self.blocks.append(
                GemmaMemoryBlock(
                    block_id=len(self.blocks),
                    start=float(timestamp),
                    end=float(timestamp),
                    embeddings=embeddings,
                    modalities=modalities,
                    retrieval_vector=normalize_vector(embeddings),
                    retrieval_text=f"video/audio memory at {float(timestamp):.2f}s",
                    has_audio=bool(has_audio),
                )
            )
            added += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return added

    def add_segment(self, video_path: Path, start_time: float, end_time: float) -> Dict[str, Any]:
        if end_time <= start_time:
            return {"memory_blocks": 0, "audio_failures": self.audio_failures}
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
            return {"memory_blocks": 0, "audio_failures": self.audio_failures}
        start_sample = timestamp_to_sampled_frame(start_time, duration, len(sampled_indices), self.args.sample_fps) or 0
        end_sample = timestamp_to_sampled_frame(end_time, duration, len(sampled_indices), self.args.sample_fps) or start_sample
        start_sample = max(0, min(len(sampled_indices), int(start_sample)))
        end_sample = max(start_sample, min(len(sampled_indices), int(end_sample)))
        positions = list(range(start_sample, end_sample))
        max_blocks = max(0, int(self.args.max_new_video_blocks_per_turn))
        if max_blocks > 0 and len(positions) > max_blocks:
            if max_blocks == 1:
                positions = [positions[len(positions) // 2]]
            else:
                positions = [
                    positions[min(len(positions) - 1, int(round(i * (len(positions) - 1) / (max_blocks - 1))))]
                    for i in range(max_blocks)
                ]
        if not positions:
            return {"memory_blocks": 0, "audio_failures": self.audio_failures}
        indices = [sampled_indices[pos] for pos in positions]
        batch_size = max(1, int(os.environ.get("REKV_GEMMA4_FRAME_BATCH", "1") or "1"))
        before_failures = self.audio_failures
        added = 0
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            frames = [Image.fromarray(frame) for frame in vr.get_batch(batch_indices).asnumpy()]
            timestamps = [idx / fps for idx in batch_indices]
            added += self.add_video_audio_blocks(video_path, frames, timestamps, tag=f"{video_path.stem}_{len(self.blocks):06d}")
        return {
            "memory_blocks": added,
            "audio_failures": self.audio_failures - before_failures,
            "total_memory_blocks": len(self.blocks),
        }

    def retrieve(self, question: str, topk: int, chunk_size: int) -> Tuple[List[GemmaMemoryBlock], Dict[str, Any]]:
        if not self.blocks or topk <= 0:
            return [], {
                "retrieval_mode": "gemma4_embedding_rekv_topk",
                "selected": [],
                "num_blocks_total": len(self.blocks),
            }
        q_vec = normalize_vector(self.text_embeds(question))
        max_end = max(block.end for block in self.blocks)
        scored: List[Tuple[float, GemmaMemoryBlock]] = []
        for block in self.blocks:
            dense = float(torch.dot(q_vec, block.retrieval_vector))
            recency = block.end / max(max_end, 1.0)
            score = 0.65 * dense + 0.35 * recency
            scored.append((score, block))
        ordered = sorted(scored, key=lambda item: item[1].block_id)
        if len(ordered) <= topk:
            selected = [block for _, block in ordered]
        else:
            chunk_size = max(1, int(chunk_size))
            if topk % chunk_size != 0:
                chunk_size = 1
            chunks = []
            for start in range(0, len(ordered), chunk_size):
                chunk = ordered[start : start + chunk_size]
                score = sum(item[0] for item in chunk) / max(1, len(chunk))
                chunks.append((score, start, chunk))
            selected_chunks = sorted(chunks, key=lambda item: item[0], reverse=True)[: max(1, topk // chunk_size)]
            selected_pairs = [item for _, _, chunk in selected_chunks for item in chunk]
            selected_pairs.sort(key=lambda item: item[1].block_id)
            selected = [block for _, block in selected_pairs[:topk]]
        selected = sorted(selected, key=lambda block: (block.start, block.block_id))
        debug = {
            "retrieval_mode": "gemma4_embedding_rekv_topk",
            "selected": [
                {
                    "id": block.block_id,
                    "start": block.start,
                    "end": block.end,
                    "length": int(block.embeddings.shape[0]),
                    "modalities": block.modalities,
                    "has_audio": block.has_audio,
                    "text": block.retrieval_text,
                }
                for block in selected
            ],
            "num_blocks_total": len(self.blocks),
            "num_selected": len(selected),
            "num_selected_with_audio": sum(1 for block in selected if block.has_audio),
            "target_retrieve_blocks": int(topk),
            "visual_block_tokens": int(self.args.visual_block_tokens),
            "audio_tokens_per_block": int(self.args.audio_tokens_per_block),
            "expected_full_memory_tokens": int(topk) * (int(self.args.visual_block_tokens) + int(self.args.audio_tokens_per_block)),
        }
        return selected, debug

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
        effective_query = retrieval_query or question
        selected, debug = self.retrieve(
            effective_query,
            topk=max(0, int(self.args.retrieve_memory_blocks)),
            chunk_size=max(1, int(self.args.retrieve_chunk_size)),
        )
        memory_payload: Optional[Dict[str, Any]]
        if selected:
            embeddings = torch.cat([block.embeddings for block in selected], dim=0)
            modalities: List[Dict[str, int]] = []
            for block in selected:
                for span in block.modalities:
                    modality = str(span.get("modality", "video"))
                    length = int(span.get("length", 0))
                    if length <= 0:
                        continue
                    if modalities and modalities[-1]["modality"] == modality:
                        modalities[-1]["length"] += length
                    else:
                        modalities.append({"modality": modality, "length": length})
            memory_payload = {"embeddings": embeddings, "modalities": modalities}
            memory_tokens = int(embeddings.shape[0])
        else:
            memory_payload = None
            memory_tokens = 0
        visible_until = f"{float(target_time):.2f}s" if target_time is not None else "the visible prefix"
        parts = [
            "Answer the streaming video question using the retrieved Gemma4 ReKV memory. Be specific and concise.",
            f"Visible video range: 0.00s to {visible_until}.",
            "The retrieved memory is injected as Gemma4 visual/audio embeddings immediately before this text.",
        ]
        if history_text:
            parts.append(history_text)
        parts.append(f"Question: {question}")
        parts.append("Give the specific answer, not a broad scene description.")
        prompt = "\n\n".join(parts)
        timing: Dict[str, Any] = {}
        answer = self.adapter.generate_answer(
            prompt,
            self.model,
            self.processor,
            memory_payload,
            temperature=temperature,
            top_p=top_p,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            generation_timing=timing,
        )
        text_tokens = int(timing.get("text_token_count") or text_token_count(self.processor, prompt))
        memory_tokens = int(timing.get("memory_token_count") or memory_tokens)
        total_context_tokens = text_tokens + memory_tokens
        debug.update(
            {
                "retrieval_query_includes_managed_context": bool(retrieval_query),
                "retrieval_query_chars": len(effective_query),
                "input_memory_tokens": memory_tokens,
                "text_prompt_tokens": text_tokens,
                "input_total_context_tokens": total_context_tokens,
                "memory_modalities": memory_payload.get("modalities") if memory_payload else [],
                "first_token_sec": timing.get("first_token_sec"),
                "full_generate_sec": timing.get("full_generate_sec"),
            }
        )
        timing["text_token_count"] = text_tokens
        timing["memory_token_count"] = memory_tokens
        timing["total_context_tokens"] = total_context_tokens
        return answer, debug, timing


def load_gemma(args: argparse.Namespace) -> Tuple[Gemma4OmniTFAdapter, Any, Any, Any]:
    adapter = Gemma4OmniTFAdapter()
    tokenizer, model, processor = adapter.load_generation_model(
        str(args.model_path),
        "auto",
        os.environ.get("HF_HUB_OFFLINE", "0") == "1",  # local_files_only
    )
    return adapter, tokenizer, model, processor


def infer_video_duration(video_path: Path) -> float:
    vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
    fps = float(vr.get_avg_fps()) or 1.0
    return float(len(vr)) / fps if fps else 0.0


def run_dialogue(
    *,
    adapter: Gemma4OmniTFAdapter,
    processor: Any,
    model: Any,
    video_path: Path,
    turns: Sequence[Turn],
    video_duration: Optional[float],
    args: argparse.Namespace,
    run_dir: Path,
    row_key: str,
) -> Dict[str, Any]:
    duration = float(video_duration or 0.0)
    if duration <= 0:
        duration = infer_video_duration(video_path)
    audio_cache_dir = args.audio_cache_dir or (run_dir / "audio_cache" / row_key)
    memory = Gemma4ReKVMemory(
        adapter=adapter,
        processor=processor,
        model=model,
        args=args,
        audio_cache_dir=audio_cache_dir,
    )
    history: List[Dict[str, str]] = []
    outputs: List[Dict[str, Any]] = []
    total_generation_sec = 0.0
    replay_current_time = 0.0

    for idx, turn in enumerate(turns, start=1):
        turn_wall_started = time.time()
        target_time = turn.timestamp
        if target_time is None:
            target_time = duration
        if duration > 0:
            target_time = min(max(float(target_time), 0.0), duration)

        previous_stream_time = float(replay_current_time)
        stream_interval_sec = max(0.0, float(target_time) - previous_stream_time)
        memory_started = time.time()
        add_stats = memory.add_segment(video_path, previous_stream_time, float(target_time))
        memory_update_sec = time.time() - memory_started
        replay_current_time = max(replay_current_time, float(target_time))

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
                adapter=adapter,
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

        answer_started = time.time()
        pred_answer, replay_debug, answer_timing = memory.generate(
            question=turn.question,
            history_text=history_text,
            target_time=float(target_time),
            retrieval_query=retrieval_query,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        generation_sec = time.time() - answer_started
        inference_response_sec = context_management_sec + generation_sec
        total_generation_sec += generation_sec

        if args.dialogue_context_mode in {"gt", "self"}:
            context_answer = turn.answer if args.dialogue_context_mode == "gt" else pred_answer
            history.append({"role": "user", "content": turn.question})
            history.append({"role": "assistant", "content": str(context_answer or "")})

        pre_question_compute_sec = memory_update_sec
        stream_residual_precompute_sec = max(0.0, pre_question_compute_sec - stream_interval_sec)
        online_response_sec = inference_response_sec + stream_residual_precompute_sec
        target_sampled_frame = timestamp_to_sampled_frame(
            float(target_time),
            duration,
            int(duration * args.sample_fps) if duration > 0 and args.sample_fps > 0 else 0,
            args.sample_fps,
        )
        first_token_sec = answer_timing.get("first_token_sec")
        full_generate_sec = answer_timing.get("full_generate_sec")
        text_tokens = answer_timing.get("text_token_count")
        memory_tokens = answer_timing.get("memory_token_count")
        total_context_tokens = answer_timing.get("total_context_tokens")
        stream_residual_parallel_memory_update_sec = max(0.0, float(memory_update_sec) - float(stream_interval_sec))
        online_rpd_background_wait_sec = max(
            float(stream_residual_parallel_memory_update_sec),
            float(context_management_sec),
        )
        inference_before_answer_sec = None
        if isinstance(full_generate_sec, (int, float)):
            inference_before_answer_sec = max(
                0.0,
                float(inference_response_sec) - float(context_management_sec) - float(full_generate_sec),
            )
        online_rpd_first_token_sec = None
        serial_first_token_rpd_sec = None
        if isinstance(first_token_sec, (int, float)) and isinstance(inference_before_answer_sec, (int, float)):
            online_rpd_first_token_sec = (
                float(online_rpd_background_wait_sec)
                + float(inference_before_answer_sec)
                + float(first_token_sec)
            )
            serial_first_token_rpd_sec = (
                float(stream_residual_precompute_sec)
                + float(context_management_sec)
                + float(inference_before_answer_sec)
                + float(first_token_sec)
            )
        online_response_parallel_sec = float(online_rpd_background_wait_sec) + max(
            0.0,
            float(inference_response_sec) - float(context_management_sec),
        )
        outputs.append(
            {
                "turn": turn.turn_id or idx,
                "question": turn.question,
                "answer": turn.answer,
                "reference_answer": turn.answer,
                "pred_answer": str(pred_answer or "").replace("\n", " "),
                "prediction": str(pred_answer or "").replace("\n", " "),
                "timestamp": turn.timestamp,
                "target_time": float(target_time),
                "target_sampled_frame": target_sampled_frame,
                "memory_mode": "gemma4_rekv_embedding",
                "dialogue_context_mode": args.dialogue_context_mode,
                "dialogue_context_manager": args.dialogue_context_manager,
                "dialogue_history_turns": len(active_history) // 2,
                "dialogue_context_raw_chars": len(raw_history_text),
                "dialogue_context_managed_chars": len(history_text),
                "dialogue_context_manager_debug": managed_context_debug,
                "replay_cache": replay_debug,
                "rekv_memory": replay_debug,
                "replay_cache_added": add_stats,
                "generation_sec": generation_sec,
                "answer_generation_sec": generation_sec,
                "answer_first_token_sec": (
                    round(float(first_token_sec), 3) if isinstance(first_token_sec, (int, float)) else None
                ),
                "answer_full_generate_sec": (
                    round(float(full_generate_sec), 3)
                    if isinstance(full_generate_sec, (int, float))
                    else round(float(generation_sec), 3)
                ),
                "answer_input_text_tokens": int(text_tokens) if isinstance(text_tokens, (int, float)) else None,
                "answer_input_memory_tokens": int(memory_tokens) if isinstance(memory_tokens, (int, float)) else None,
                "answer_input_total_context_tokens": (
                    int(total_context_tokens) if isinstance(total_context_tokens, (int, float)) else None
                ),
                "answer_generation_timing": {
                    key: (round(float(value), 3) if isinstance(value, float) else value)
                    for key, value in answer_timing.items()
                },
                "context_management_sec": context_management_sec,
                "inference_response_sec": inference_response_sec,
                "video_processing_sec": 0.0,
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
        "max_new_video_blocks_per_turn": args.max_new_video_blocks_per_turn,
        "retrieve_memory_blocks": args.retrieve_memory_blocks,
        "visual_block_tokens": args.visual_block_tokens,
        "audio_tokens_per_block": args.audio_tokens_per_block,
        "memory_mode": "gemma4_rekv_embedding",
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
        {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "backend": "gemma4_rekv_embedding_transformers",
            "fair_context_budget": {
                "memory_cap_target_tokens": 4096,
                "target_retrieve_blocks": int(args.retrieve_memory_blocks),
                "visual_block_tokens": int(args.visual_block_tokens),
                "audio_tokens_per_block": int(args.audio_tokens_per_block),
                "expected_memory_tokens_when_full": int(args.retrieve_memory_blocks)
                * (int(args.visual_block_tokens) + int(args.audio_tokens_per_block)),
                "dialogue_context_mode": args.dialogue_context_mode,
                "dialogue_context_manager": args.dialogue_context_manager,
                "dialogue_context_manager_max_new_tokens": int(args.dialogue_context_manager_max_new_tokens),
                "dialogue_context_manager_max_chars": int(args.dialogue_context_manager_max_chars),
            },
            "cache_env": {
                key: os.environ.get(key)
                for key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "XDG_CACHE_HOME")
            },
        },
    )

    rows = load_json(args.dataset)
    video_map = load_video_map(args.video_map)
    completed = load_completed(predictions_jsonl) if args.resume else set()
    adapter = tokenizer = model = processor = None
    if not args.dry_run:
        adapter, tokenizer, model, processor = load_gemma(args)

    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    processed = 0
    started = time.time()
    iterable = rows[: args.limit] if args.limit is not None else rows
    for index, row in enumerate(tqdm(iterable, desc="gemma4-rekv-dialogues")):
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
            skipped.append({"id": rid, "video_id": row.get("video_id"), "reason": "missing_video", "num_turns": len(turns)})
            if args.dry_run and args.allow_missing_video:
                continue
            continue

        base_record = {
            "id": rid,
            "dataset_id": rid,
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
            assert adapter is not None and model is not None and processor is not None
            try:
                result = base_record | run_dialogue(
                    adapter=adapter,
                    processor=processor,
                    model=model,
                    video_path=video_path,
                    turns=turns,
                    video_duration=safe_float(row.get("video_duration") or row.get("duration")),
                    args=args,
                    run_dir=run_dir,
                    row_key=rid,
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
    summary = {
        "run_dir": str(run_dir),
        "dataset": str(args.dataset),
        "model": "dry-run" if args.dry_run else str(args.model_path),
        "backend": "gemma4_rekv_embedding_transformers",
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
    raise SystemExit(main())
