#!/usr/bin/env python3
"""Run multi-turn dialogue inference with ReKV's own streaming path.

This runner mirrors the layout of StreamChat's multiturn_dialogue_inference
folder, but keeps ReKV's own inference semantics:

1. Load one VideoQA model with the same load functions used by video_qa/run_eval.py.
2. For each dialogue, keep a single ReKV KV cache alive across turns.
3. Encode only the newly available video segment before each question.
4. Answer each turn through qa_model.question_answering(...).
5. Write incremental JSONL outputs plus a compact summary.

It supports both the generated multi-turn dialogue JSON from video_to_dialogue
(`dialogue: [{q, a, timestamp, ...}]`) and ReKV's benchmark annotation format
(`conversations: [{question, answer, start_time/end_time or temporal_windows}]`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from decord import VideoReader, cpu
from tqdm import tqdm
from transformers import logging as hf_logging

SCRIPT_DIR = Path(__file__).resolve().parent
REKV_ROOT = SCRIPT_DIR.parent
PACKAGE_ROOT = Path(os.environ.get("STREAMMT_PACKAGE_ROOT", Path(__file__).resolve().parents[4]))
DEFAULT_DATASET = PACKAGE_ROOT / "data" / "streammt_bench.json"
DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "work" / "eval" / "predictions"
DEFAULT_CACHE_DIR = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
DEFAULT_PRECOMPUTED_ASR_DIR = PACKAGE_ROOT / "work" / "asr"
VIDEO_EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv", ".npy")

sys.path.insert(0, str(REKV_ROOT))

try:
    from video_qa.base import MODELS, BaseVQA  # noqa: E402
except ModuleNotFoundError:
    # The model-specific environments do not install the upstream ReKV
    # backends (video_qa.base). Keep the dataset/subtitle helpers importable for direct runners.
    MODELS = {}

    class BaseVQA:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs


@dataclass
class Turn:
    turn_id: int
    question: str
    answer: Optional[str]
    timestamp: Optional[float]
    raw: Dict[str, Any]


class MockReKVModel:
    """Tiny model used to validate the multi-turn control flow without a GPU."""

    def __init__(self) -> None:
        self.encoded_frames = 0
        self.num_encode_calls = 0
        self.subtitle_blocks = 0

    def clear_cache(self) -> None:
        self.encoded_frames = 0
        self.num_encode_calls = 0
        self.subtitle_blocks = 0

    def encode_init_prompt(self) -> None:
        return None

    def encode_video(self, video: torch.Tensor) -> None:
        self.num_encode_calls += 1
        self.encoded_frames += int(len(video))

    def encode_subtitle_text(self, text: str, block_size: Optional[int] = None) -> int:
        del block_size
        tokens = len(str(text).split())
        self.subtitle_blocks += max(1, (tokens + 195) // 196) if tokens else 0
        return tokens

    def count_text_blocks(self, text: str, block_size: Optional[int] = None) -> int:
        block_size = int(block_size or 196)
        tokens = len(str(text).split())
        return max(1, (tokens + block_size - 1) // block_size) if tokens else 0

    def num_subtitle_blocks(self) -> int:
        return self.subtitle_blocks

    def add_subtitle_video_alignment(
        self,
        video_start_block: int,
        video_end_block: int,
        subtitle_start_block: int,
        subtitle_end_block: int,
    ) -> None:
        del video_start_block, video_end_block, subtitle_start_block, subtitle_end_block

    def encode_text_into_main_cache(
        self,
        text: str,
        block_size: Optional[int] = None,
        max_blocks: Optional[int] = None,
    ) -> int:
        del block_size, max_blocks
        return len(str(text).split())

    def get_prompt(self, query: str, mc: bool = False) -> str:
        if mc:
            return f"Question: {query}\nOnly answer with the best option."
        return query

    def question_answering(
        self,
        input_text: Dict[str, str],
        max_new_tokens: int = 128,
        retrieved_indices: Optional[Any] = None,
    ) -> str:
        del max_new_tokens, retrieved_indices
        question = input_text.get("question", "")
        return f"[mock answer after {self.encoded_frames} frames] {question[:80]}"


class MultiTurnReKVRunner(BaseVQA):
    def __init__(
        self,
        *,
        sample_fps: float,
        qa_model: Any,
        qa_processor: Any = None,
        retrieve_size: int = 64,
        chunk_size: int = 1,
        enable_subtitle_kv: bool = False,
        subtitle_kv_mode: str = "separate",
        precomputed_asr_dir: Optional[Path] = None,
        subtitle_block_size: Optional[int] = None,
        subtitle_retrieve_size: int = 8,
        subtitle_pair_retrieval: bool = True,
        paired_video_radius: int = 2,
        paired_subtitle_radius: int = 1,
        mixed_frame_window_size: int = 4,
        mixed_placement: str = "replace",
        mixed_subtitle_max_blocks_per_window: int = 1,
    ) -> None:
        super().__init__(
            anno=[{"conversations": [{}]}],
            save_dir=".",
            sample_fps=sample_fps,
            qa_model=qa_model,
            qa_processor=qa_processor,
            retrieve_size=retrieve_size,
            chunk_size=chunk_size,
        )
        self.enable_subtitle_kv = enable_subtitle_kv
        self.subtitle_kv_mode = subtitle_kv_mode
        self.precomputed_asr_dir = precomputed_asr_dir
        self.subtitle_block_size = subtitle_block_size
        self.subtitle_retrieve_size = subtitle_retrieve_size
        self.subtitle_pair_retrieval = subtitle_pair_retrieval
        self.paired_video_radius = paired_video_radius
        self.paired_subtitle_radius = paired_subtitle_radius
        self.mixed_frame_window_size = max(1, int(mixed_frame_window_size))
        self.mixed_placement = mixed_placement
        self.mixed_subtitle_max_blocks_per_window = max(1, int(mixed_subtitle_max_blocks_per_window))

    def load_video(self, video_path: Path) -> Tuple[torch.Tensor, float, float]:
        if video_path.suffix == ".npy":
            video = np.load(video_path)
            fps = 1.0
            if self.sample_fps <= 0:
                frame_idx = list(range(len(video)))
            else:
                step = max(1, int(round(fps / self.sample_fps)))
                frame_idx = list(range(0, len(video), step))
            sampled = video[frame_idx]
            duration = float(len(video)) / fps if fps else float(len(video))
            return torch.from_numpy(sampled), fps, duration

        vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
        fps = float(vr.get_avg_fps())
        if fps <= 0:
            fps = 1.0
        if self.sample_fps <= 0:
            frame_idx = list(range(len(vr)))
        else:
            step = max(1, int(round(fps / self.sample_fps)))
            frame_idx = list(range(0, len(vr), step))
        video = vr.get_batch(frame_idx).asnumpy()
        duration = float(len(vr)) / fps if fps else float(len(vr))
        return torch.from_numpy(video), fps, duration

    def answer_turn(self, question: str, max_new_tokens: int, *, use_subtitle_kv: bool = False) -> str:
        input_text = {
            "question": question,
            "prompt": self.qa_model.get_prompt(question),
            "use_subtitle_kv": use_subtitle_kv,
            "subtitle_retrieve_size": self.subtitle_retrieve_size,
            "subtitle_pair_retrieval": self.subtitle_pair_retrieval,
            "paired_video_radius": self.paired_video_radius,
            "paired_subtitle_radius": self.paired_subtitle_radius,
        }
        answer = self.qa_model.question_answering(input_text, max_new_tokens=max_new_tokens)
        return str(answer).replace("\n", "")

    @torch.inference_mode()
    def run_dialogue(
        self,
        video_path: Path,
        turns: Sequence[Turn],
        *,
        video_duration: Optional[float],
        max_new_tokens: int,
    ) -> Dict[str, Any]:
        video_tensor, sampled_fps, inferred_duration = self.load_video(video_path)
        duration = float(video_duration or inferred_duration or 0.0)
        total_frames = len(video_tensor)
        subtitle_segments = load_precomputed_subtitle_segments(video_path, self.precomputed_asr_dir)
        subtitle_kv_enabled = bool(self.enable_subtitle_kv and subtitle_segments)
        mixed_subtitle_kv_enabled = subtitle_kv_enabled and self.subtitle_kv_mode == "mixed"
        separate_subtitle_kv_enabled = subtitle_kv_enabled and self.subtitle_kv_mode == "separate"

        self.qa_model.clear_cache()
        self.qa_model.encode_init_prompt()

        current_frame = 0
        current_subtitle_time = 0.0
        outputs: List[Dict[str, Any]] = []
        total_generation_sec = 0.0

        for idx, turn in enumerate(turns, start=1):
            target_frame = timestamp_to_sampled_frame(turn.timestamp, duration, total_frames, self.sample_fps)
            if target_frame is None:
                # If no timestamp exists, expose the whole video before the first turn.
                target_frame = total_frames
            target_frame = max(current_frame, min(total_frames, int(target_frame)))

            encoded_frames = 0
            target_time = sampled_frame_to_timestamp(target_frame, duration, total_frames)
            subtitle_debug = {
                "enabled": subtitle_kv_enabled,
                "mode": self.subtitle_kv_mode if subtitle_kv_enabled else "none",
                "segments_this_turn": 0,
                "chars_this_turn": 0,
                "tokens_encoded_this_turn": 0,
                "subtitle_start": current_subtitle_time,
                "subtitle_end": None,
                "mixed_frame_windows": [],
            }
            segment_start_frame = current_frame
            if target_frame > current_frame:
                if mixed_subtitle_kv_enabled and target_time is not None:
                    mixed_stats = self.encode_mixed_video_subtitle_segment(
                        video_tensor,
                        subtitle_segments,
                        current_frame,
                        target_frame,
                        current_subtitle_time,
                        target_time,
                        duration,
                        total_frames,
                    )
                    encoded_frames = int(mixed_stats["encoded_frames"])
                    subtitle_debug.update(
                        {
                            "segments_this_turn": mixed_stats["segments_this_turn"],
                            "chars_this_turn": mixed_stats["chars_this_turn"],
                            "tokens_encoded_this_turn": mixed_stats["tokens_encoded_this_turn"],
                            "subtitle_end": target_time,
                            "preview": mixed_stats["preview"],
                            "mixed_frame_windows": mixed_stats["mixed_frame_windows"],
                        }
                    )
                    current_subtitle_time = target_time
                else:
                    segment = video_tensor[current_frame:target_frame]
                    self.qa_model.encode_video(segment)
                    encoded_frames = int(len(segment))
                current_frame = target_frame

            if separate_subtitle_kv_enabled and target_time is not None and target_time > current_subtitle_time:
                subtitle_text, used_segments = format_subtitle_window(
                    subtitle_segments,
                    current_subtitle_time,
                    target_time,
                )
                if subtitle_text:
                    subtitle_start_block = self.qa_model.num_subtitle_blocks()
                    subtitle_num_blocks = self.qa_model.count_text_blocks(
                        subtitle_text,
                        block_size=self.subtitle_block_size,
                    )
                    encoded_tokens = self.qa_model.encode_subtitle_text(
                        subtitle_text,
                        block_size=self.subtitle_block_size,
                    )
                    self.qa_model.add_subtitle_video_alignment(
                        segment_start_frame,
                        target_frame,
                        subtitle_start_block,
                        subtitle_start_block + subtitle_num_blocks,
                    )
                    subtitle_debug.update(
                        {
                            "segments_this_turn": len(used_segments),
                            "chars_this_turn": len(subtitle_text),
                            "tokens_encoded_this_turn": int(encoded_tokens),
                            "subtitle_blocks_this_turn": int(subtitle_num_blocks),
                            "video_block_start": segment_start_frame,
                            "video_block_end": target_frame,
                            "subtitle_block_start": subtitle_start_block,
                            "subtitle_block_end": subtitle_start_block + subtitle_num_blocks,
                            "subtitle_end": target_time,
                            "preview": subtitle_text[:300],
                        }
                    )
                current_subtitle_time = target_time

            start = time.time()
            pred_answer = self.answer_turn(
                turn.question,
                max_new_tokens=max_new_tokens,
                use_subtitle_kv=separate_subtitle_kv_enabled,
            )
            generation_sec = time.time() - start
            total_generation_sec += generation_sec

            outputs.append(
                {
                    "turn": turn.turn_id or idx,
                    "question": turn.question,
                    "answer": turn.answer,
                    "pred_answer": pred_answer,
                    "timestamp": turn.timestamp,
                    "target_sampled_frame": target_frame,
                    "encoded_frames_this_turn": encoded_frames,
                    "encoded_frames_total": current_frame,
                    "subtitle_kv": subtitle_debug,
                    "generation_sec": generation_sec,
                    "raw_turn": turn.raw,
                }
            )

        return {
            "video_path": str(video_path),
            "video_duration": duration,
            "sampled_fps": sampled_fps,
            "num_sampled_frames": total_frames,
            "subtitle_kv_enabled": subtitle_kv_enabled,
            "subtitle_kv_mode": self.subtitle_kv_mode if subtitle_kv_enabled else "none",
            "subtitle_num_segments": len(subtitle_segments),
            "turn_outputs": outputs,
            "total_generation_sec": total_generation_sec,
            "avg_generation_sec_per_turn": total_generation_sec / len(outputs) if outputs else 0.0,
        }

    def encode_mixed_video_subtitle_segment(
        self,
        video_tensor: torch.Tensor,
        subtitle_segments: Sequence[Dict[str, Any]],
        start_frame: int,
        end_frame: int,
        start_time: float,
        end_time: float,
        duration: float,
        total_frames: int,
    ) -> Dict[str, Any]:
        """Append frame-window-aligned video and subtitle units into the main cache.

        StreamChat places transcript text beside the visual memory unit that
        represents the same time span. Here a short sampled-frame window is the
        visual unit. In replace mode, subtitle blocks occupy slots that would
        otherwise be visual frames; in insert mode, all frames are kept and
        subtitles are appended after the window. ReKV's retrieval path remains
        the normal main-cache retrieval.
        """
        encoded_frames = 0
        encoded_tokens = 0
        used_segment_count = 0
        chars = 0
        previews: List[str] = []
        window_debug: List[Dict[str, Any]] = []
        window_size = max(1, int(self.mixed_frame_window_size))

        for frame_start in range(start_frame, end_frame, window_size):
            frame_end = min(end_frame, frame_start + window_size)
            window_start_time, window_end_time = sampled_frame_interval(
                frame_start,
                duration,
                total_frames,
                fallback_start=start_time,
                fallback_end=end_time,
            )
            _, window_end_time = sampled_frame_interval(
                frame_end - 1,
                duration,
                total_frames,
                fallback_start=start_time,
                fallback_end=end_time,
            )
            subtitle_text, used_segments = format_subtitle_window(
                subtitle_segments,
                window_start_time,
                window_end_time,
                assign_by_midpoint=True,
                include_end=frame_end == end_frame,
            )
            window_tokens = 0
            frame_count = int(frame_end - frame_start)
            text_blocks = 0
            if subtitle_text:
                text_blocks = self.mixed_subtitle_max_blocks_per_window
            if self.mixed_placement == "replace" and subtitle_text:
                visual_frame_count = max(0, frame_count - text_blocks)
            else:
                visual_frame_count = frame_count

            if visual_frame_count > 0:
                self.qa_model.encode_video(video_tensor[frame_start:frame_start + visual_frame_count])
                encoded_frames += visual_frame_count

            if subtitle_text:
                window_tokens = int(
                    self.qa_model.encode_text_into_main_cache(
                        subtitle_text,
                        block_size=self.subtitle_block_size,
                        max_blocks=text_blocks if self.mixed_placement == "replace" else None,
                    )
                )
                encoded_tokens += window_tokens
                used_segment_count += len(used_segments)
                chars += len(subtitle_text)
                if not previews:
                    previews.append(subtitle_text[:300])

            if used_segments:
                window_debug.append(
                    {
                        "frame_start": frame_start,
                        "frame_end": frame_end,
                        "start": window_start_time,
                        "end": window_end_time,
                        "encoded_frames": visual_frame_count,
                        "replaced_frames": frame_count - visual_frame_count,
                        "subtitle_segments": len(used_segments),
                        "subtitle_chars": len(subtitle_text),
                        "subtitle_tokens": window_tokens,
                    }
                )

        return {
            "encoded_frames": encoded_frames,
            "segments_this_turn": used_segment_count,
            "chars_this_turn": chars,
            "tokens_encoded_this_turn": encoded_tokens,
            "preview": previews[0] if previews else "",
            "mixed_frame_windows": window_debug,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ReKV on multi-turn dialogue data.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--video-root", type=Path, default=None)
    parser.add_argument("--video-map", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--model", choices=sorted(MODELS.keys()), default="llava_ov_0.5b")
    parser.add_argument("--sample-fps", "--sample_fps", dest="sample_fps", type=float, default=0.5)
    parser.add_argument("--n-local", "--n_local", dest="n_local", type=int, default=15000)
    parser.add_argument("--retrieve-size", "--retrieve_size", dest="retrieve_size", type=int, default=64)
    parser.add_argument("--retrieve-chunk-size", "--retrieve_chunk_size", dest="retrieve_chunk_size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--enable-subtitle-kv", action="store_true", help="Stream precomputed ASR subtitles into a retrievable KV-cache.")
    parser.add_argument(
        "--subtitle-kv-mode",
        choices=("separate", "mixed"),
        default="separate",
        help=(
            "separate keeps subtitles in a second KV-cache and merges retrieved KV at answer time; "
            "mixed appends frame-aligned subtitle blocks into the main video KV-cache."
        ),
    )
    parser.add_argument("--precomputed-asr-dir", type=Path, default=DEFAULT_PRECOMPUTED_ASR_DIR)
    parser.add_argument("--subtitle-block-size", type=int, default=None, help="Token block size for subtitle KV-cache; defaults to the model frame-token block size.")
    parser.add_argument("--subtitle-retrieve-size", type=int, default=8, help="Number of subtitle KV blocks to retrieve and merge with retrieved video KV blocks.")
    parser.add_argument("--no-subtitle-pair-retrieval", dest="subtitle_pair_retrieval", action="store_false", help="Disable paired video<->subtitle block expansion in separate subtitle mode.")
    parser.add_argument("--paired-video-radius", type=int, default=2, help="Neighbor video blocks added for each retrieved subtitle block.")
    parser.add_argument("--paired-subtitle-radius", type=int, default=1, help="Neighbor subtitle blocks added for each retrieved video block.")
    parser.add_argument("--mixed-frame-window-size", type=int, default=4, help="Number of sampled frames encoded before appending their aligned subtitles in mixed mode.")
    parser.add_argument(
        "--mixed-placement",
        choices=("replace", "insert"),
        default="replace",
        help="replace swaps subtitle blocks into visual frame slots; insert keeps all frames and appends subtitles.",
    )
    parser.add_argument(
        "--mixed-subtitle-max-blocks-per-window",
        type=int,
        default=1,
        help="Maximum 196-token subtitle blocks used per frame window in replace mode.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--selection-mode", choices=("by_reward", "by_combined"), default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Only parse rows and resolve videos; do not load a model.")
    parser.add_argument("--mock-model", action="store_true", help="Run the full loop with a tiny mock model.")
    parser.add_argument("--allow-missing-video", action="store_true", help="Do not fail dry-run rows with missing videos.")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def configure_cache(cache_dir: Path) -> None:
    cache_dir = cache_dir.resolve()
    os.environ.setdefault("HF_HOME", str(cache_dir / "huggingface"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_dir / "huggingface" / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_dir / "huggingface" / "transformers"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))
    os.environ.setdefault("PIP_CACHE_DIR", str(cache_dir / "pip"))


def load_json(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in ("data", "annotations", "items"):
            if isinstance(data.get(key), list):
                return data[key]
        raise ValueError(f"Unsupported dataset dict format: {path}")
    if not isinstance(data, list):
        raise ValueError(f"Unsupported dataset format: {path}")
    return data


def load_video_map(path: Optional[Path]) -> Dict[str, str]:
    if not path:
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("--video-map must be a JSON object mapping video_id to path")
    return {str(k): str(v) for k, v in data.items()}


def resolve_video_path(row: Dict[str, Any], dataset_path: Path, video_root: Optional[Path], video_map: Dict[str, str]) -> Optional[Path]:
    video_id = str(row.get("video_id") or row.get("id") or "")
    if video_id and video_id in video_map:
        return Path(video_map[video_id]).expanduser().resolve()

    candidates: List[Path] = []
    raw_video_path = row.get("video_path") or row.get("video") or row.get("path")
    if raw_video_path:
        raw = Path(str(raw_video_path)).expanduser()
        candidates.append(raw if raw.is_absolute() else (REKV_ROOT / raw))
        candidates.append(raw if raw.is_absolute() else (dataset_path.parent / raw))
        if video_root:
            candidates.append(video_root / raw.name)
            candidates.append(video_root / raw)

    if video_root and video_id:
        for ext in VIDEO_EXTENSIONS:
            candidates.append(video_root / f"{video_id}{ext}")
        candidates.extend(video_root.glob(f"**/{video_id}.*"))

    for candidate in candidates:
        try:
            if candidate.exists():
                return candidate.resolve()
        except OSError:
            continue
    return None


def normalize_turns(row: Dict[str, Any]) -> List[Turn]:
    raw_turns = row.get("dialogue") or row.get("conversations") or row.get("messages") or []
    turns: List[Turn] = []
    for idx, raw in enumerate(raw_turns, start=1):
        if not isinstance(raw, dict):
            continue
        question = raw.get("q") or raw.get("question") or raw.get("user") or raw.get("content")
        if not question:
            continue
        answer = raw.get("a") or raw.get("answer") or raw.get("assistant")
        timestamp = extract_turn_timestamp(raw)
        turns.append(
            Turn(
                turn_id=int(raw.get("turn") or raw.get("turn_id") or idx),
                question=str(question),
                answer=None if answer is None else str(answer),
                timestamp=timestamp,
                raw=raw,
            )
        )
    return turns


def extract_turn_timestamp(raw: Dict[str, Any]) -> Optional[float]:
    for key in ("timestamp", "ask_time", "time", "t_seen", "end_time"):
        value = raw.get(key)
        if value is not None:
            return safe_float(value)
    if raw.get("temporal_windows"):
        windows = raw["temporal_windows"]
        try:
            return max(float(w[1]) for w in windows if len(w) >= 2)
        except Exception:
            return None
    start = safe_float(raw.get("start_time"))
    end = safe_float(raw.get("end_time"))
    if end is not None:
        return end
    return start


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
        if math.isnan(out):
            return None
        return out
    except (TypeError, ValueError):
        return None


def timestamp_to_sampled_frame(timestamp: Optional[float], duration: float, total_frames: int, sample_fps: float) -> Optional[int]:
    if timestamp is None:
        return None
    if timestamp < 0:
        return 0
    if sample_fps > 0:
        frame = int(math.ceil(timestamp * sample_fps))
    elif duration > 0:
        frame = int(math.ceil((timestamp / duration) * total_frames))
    else:
        frame = total_frames
    return max(0, min(total_frames, frame))


def sampled_frame_to_timestamp(frame: int, duration: float, total_frames: int) -> Optional[float]:
    if total_frames <= 0:
        return None
    if duration > 0:
        return duration * max(0, min(total_frames, int(frame))) / total_frames
    return float(max(0, int(frame)))


def sampled_frame_interval(
    frame: int,
    duration: float,
    total_frames: int,
    *,
    fallback_start: float,
    fallback_end: float,
) -> Tuple[float, float]:
    start = sampled_frame_to_timestamp(frame, duration, total_frames)
    end = sampled_frame_to_timestamp(frame + 1, duration, total_frames)
    if start is None or end is None or end <= start:
        return fallback_start, fallback_end
    return float(start), float(end)


def find_precomputed_asr_path(video_path: Path, precomputed_asr_dir: Optional[Path]) -> Optional[Path]:
    if not precomputed_asr_dir:
        return None
    stem = video_path.stem
    candidates = [
        precomputed_asr_dir / f"{stem}_transcription.json",
        precomputed_asr_dir / f"{stem}.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_precomputed_subtitle_segments(video_path: Path, precomputed_asr_dir: Optional[Path]) -> List[Dict[str, Any]]:
    path = find_precomputed_asr_path(video_path, precomputed_asr_dir)
    if path is None:
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []

    raw_segments = data.get("segments") if isinstance(data, dict) else data
    if not isinstance(raw_segments, list):
        return []

    segments: List[Dict[str, Any]] = []
    for raw in raw_segments:
        if not isinstance(raw, dict):
            continue
        start = safe_float(raw.get("start"))
        end = safe_float(raw.get("end"))
        text = str(raw.get("text") or "").strip()
        if start is None or end is None or end <= start or not text:
            continue
        segments.append({"start": start, "end": end, "text": text})
    return segments


def format_subtitle_window(
    segments: Sequence[Dict[str, Any]],
    start_time: float,
    end_time: float,
    *,
    assign_by_midpoint: bool = False,
    include_end: bool = True,
) -> Tuple[str, List[Dict[str, Any]]]:
    if end_time <= start_time:
        return "", []
    used: List[Dict[str, Any]] = []
    lines: List[str] = []
    for segment in segments:
        seg_start = safe_float(segment.get("start"))
        seg_end = safe_float(segment.get("end"))
        text = str(segment.get("text") or "").strip()
        if seg_start is None or seg_end is None or not text:
            continue
        if assign_by_midpoint:
            midpoint = (seg_start + seg_end) / 2.0
            if midpoint < start_time:
                continue
            if include_end:
                if midpoint > end_time:
                    continue
            elif midpoint >= end_time:
                continue
        else:
            if seg_end <= start_time or seg_start > end_time:
                continue
        used.append(segment)
        lines.append(f"[{seg_start:.2f}s-{seg_end:.2f}s] {text}")
    if not lines:
        return "", []
    return "Transcript memory for the newly visible video segment:\n" + "\n".join(lines), used


def row_id(row: Dict[str, Any], index: int) -> str:
    return str(row.get("id") or row.get("sample_id") or row.get("video_id") or index)


def load_completed(predictions_jsonl: Path) -> set[str]:
    completed: set[str] = set()
    if not predictions_jsonl.exists():
        return completed
    with predictions_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in item:
                completed.add(str(item["id"]))
    return completed


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def jsonable_args(args: argparse.Namespace) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in vars(args).items():
        out[key] = str(value) if isinstance(value, Path) else value
    return out


def build_run_dir(args: argparse.Namespace) -> Path:
    run_name = args.run_name or datetime.now().strftime("rekv_multiturn_%Y%m%d_%H%M%S")
    return args.output_root / run_name


def load_videoqa_model(args: argparse.Namespace) -> Tuple[Any, Any]:
    model_cfg = MODELS[args.model]
    load_func = model_cfg["load_func"]
    model_path = model_cfg["model_path"]
    return load_func(
        model_path=model_path,
        n_local=args.n_local,
        topk=args.retrieve_size,
        chunk_size=args.retrieve_chunk_size,
    )


def should_keep_row(row: Dict[str, Any], selection_mode: Optional[str]) -> bool:
    if not selection_mode:
        return True
    modes = row.get("selection_modes")
    if isinstance(modes, list):
        return selection_mode in modes
    source = row.get("selection_source")
    return source == selection_mode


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
            "cache_env": {
                k: os.environ.get(k)
                for k in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "XDG_CACHE_HOME")
            }
        },
    )

    rows = load_json(args.dataset)
    video_map = load_video_map(args.video_map)
    completed = load_completed(predictions_jsonl) if args.resume else set()

    if args.mock_model:
        qa_model, qa_processor = MockReKVModel(), None
    elif args.dry_run:
        qa_model, qa_processor = None, None
    else:
        qa_model, qa_processor = load_videoqa_model(args)

    runner = None
    if qa_model is not None:
        runner = MultiTurnReKVRunner(
            sample_fps=args.sample_fps,
            qa_model=qa_model,
            qa_processor=qa_processor,
            retrieve_size=args.retrieve_size,
            chunk_size=args.retrieve_chunk_size,
            enable_subtitle_kv=args.enable_subtitle_kv,
            subtitle_kv_mode=args.subtitle_kv_mode,
            precomputed_asr_dir=args.precomputed_asr_dir,
            subtitle_block_size=args.subtitle_block_size,
            subtitle_retrieve_size=args.subtitle_retrieve_size,
            subtitle_pair_retrieval=args.subtitle_pair_retrieval,
            paired_video_radius=args.paired_video_radius,
            paired_subtitle_radius=args.paired_subtitle_radius,
            mixed_frame_window_size=args.mixed_frame_window_size,
            mixed_placement=args.mixed_placement,
            mixed_subtitle_max_blocks_per_window=args.mixed_subtitle_max_blocks_per_window,
        )

    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    processed = 0
    started = time.time()

    iterable = rows[: args.limit] if args.limit is not None else rows
    for index, row in enumerate(tqdm(iterable, desc="dialogues")):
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
            assert runner is not None
            try:
                run_result = runner.run_dialogue(
                    video_path,
                    turns,
                    video_duration=safe_float(row.get("video_duration") or row.get("duration")),
                    max_new_tokens=args.max_new_tokens,
                )
                result = base_record | run_result
            except Exception as exc:  # keep long runs resumable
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
        "model": "mock" if args.mock_model else ("dry-run" if args.dry_run else args.model),
        "processed": processed,
        "skipped": len(skipped),
        "elapsed_sec": elapsed,
        "avg_generation_sec_per_turn": avg_generation_time(results),
        "created_at": datetime.now().isoformat(),
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def avg_generation_time(results: Sequence[Dict[str, Any]]) -> float:
    values = [safe_float(item.get("avg_generation_sec_per_turn")) for item in results]
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
