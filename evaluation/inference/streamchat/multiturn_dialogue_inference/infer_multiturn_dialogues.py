#!/usr/bin/env python3
"""Replay collected multi-turn dialogues with StreamChat's original logic.

This runner intentionally reuses the functions from
``inference_streaming_longva_v2.py`` instead of reimplementing video sampling or
generation. For each dialogue row it:

1. Converts turn timestamps into the original ``frame_line = [0] + time_line``.
2. Processes each segment ``start -> end`` with
   ``video_reader_thread_with_embedding``.
3. Updates the original StreamChat short/long memory buffers with
   ``updating_memory_buffer``.
4. Answers the turn with ``inference_thread_with_memory_and_dialogue_retrival_test``.
5. Updates the text memory with ``save_local_memory`` and ``enter_name``.

Outputs are still isolated under ``multiturn_dialogue_inference/results/<run>/``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
import subprocess
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


SCRIPT_DIR = Path(__file__).resolve().parent
STREAMCHAT_ROOT = SCRIPT_DIR.parent
PACKAGE_ROOT = Path(os.environ.get("STREAMMT_PACKAGE_ROOT", Path(__file__).resolve().parents[4]))
DEFAULT_DATASET = PACKAGE_ROOT / "data" / "streammt_bench.json"
DEFAULT_CACHE_DIR = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "work" / "eval" / "predictions"
DEFAULT_SUMMARY_MODEL_PATH = ""
DEFAULT_PRECOMPUTED_ASR_DIR = PACKAGE_ROOT / "work" / "asr"
VIDEO_EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv")


sys.path.insert(0, str(STREAMCHAT_ROOT))

import inference_streaming_longva_v2 as streamchat  # noqa: E402
from model_backends import ModelBackendAdapter, get_model_backend  # noqa: E402
from longva.mm_utils import get_model_name_from_path  # noqa: E402
from longva.utils import disable_torch_init  # noqa: E402
import memory_bank.memory_retrieval.local_doc_qa as local_doc_qa_module  # noqa: E402
from memory_bank.memory_retrieval.local_doc_qa import LocalMemoryRetrieval  # noqa: E402
from memory_bank.memory_retrieval.configs import model_config  # noqa: E402
from memory_bank.memory_utils import enter_name, save_local_memory  # noqa: E402
from memory_bank.prompt_utils import only_related_prompt_dict_ego  # noqa: E402


def get_ffmpeg_binary() -> str:
    env_binary = os.environ.get("FFMPEG_BINARY")
    if env_binary:
        return env_binary
    path_binary = shutil.which("ffmpeg")
    if path_binary:
        return path_binary
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run collected dialogues with StreamChat's original streaming memory pipeline."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--video-root", type=Path, default=None)
    parser.add_argument("--video-map", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    default_local_files_only = (
        os.environ.get("HF_LOCAL_FILES_ONLY") == "1"
        or os.environ.get("HF_HUB_OFFLINE") == "1"
        or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    )
    parser.add_argument(
        "--hf-local-files-only",
        action="store_true",
        default=default_local_files_only,
        help="Load Hugging Face models from the local cache/snapshot only; avoids network metadata requests.",
    )
    parser.add_argument(
        "--no-hf-local-files-only",
        dest="hf_local_files_only",
        action="store_false",
        help="Allow Hugging Face model loading to contact the network.",
    )

    parser.add_argument("--model-name", "--model-path", dest="model_name", default="lmms-lab/LongVA-7B-DPO")
    parser.add_argument(
        "--summary-model-path",
        default=str(DEFAULT_SUMMARY_MODEL_PATH),
        help=(
            "Optional text model used for parent long-memory summaries. "
            "Leave empty to reuse the main/memory model, matching the original StreamChat flow."
        ),
    )
    parser.add_argument(
        "--summary-device-map",
        default=os.environ.get("SUMMARY_DEVICE_MAP", "auto"),
        help="device_map for loading --summary-model-path, e.g. auto or cuda:0.",
    )
    parser.add_argument("--embedding-model-id", default="mixedbread-ai/mxbai-colbert-large-v1")
    parser.add_argument(
        "--memory-embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Embedding model used by StreamChat text memory retrieval.",
    )
    parser.add_argument("--loader-model-name", default="llava_qwen")
    parser.add_argument(
        "--model-backend",
        choices=("longva_qwen", "qwen3_5", "qwen3_omni", "qwen3_omni_tf", "qwen2_5_omni_tf", "gemma4_omni_tf"),
        default="longva_qwen",
        help=(
            "Backend adapter used for model loading, frame encoding, and generation. "
            "qwen3_omni uses vLLM for Omni generation; qwen3_omni_tf, qwen2_5_omni_tf and gemma4_omni_tf use Transformers."
        ),
    )
    parser.add_argument("--conv-mode", default="qwen_1_5")
    parser.add_argument("--mode", default="on_line")
    parser.add_argument("--language", default="en")
    parser.add_argument("--main-device", default="cuda:0")
    parser.add_argument("--memory-device", default="cuda:1")
    parser.add_argument(
        "--main-device-map",
        default=None,
        help="Optional device_map for loading the main LongVA model, e.g. auto.",
    )
    parser.add_argument(
        "--memory-device-map",
        default=None,
        help="Optional device_map for loading the memory-update LongVA model, e.g. auto.",
    )
    parser.add_argument("--gpus", default=None, help="Optional CUDA_VISIBLE_DEVICES value.")

    parser.add_argument("--enable-audio-asr", action="store_true", help="Transcribe segment audio with ASR.")
    parser.add_argument(
        "--asr-backend",
        choices=("whisper", "faster-whisper"),
        default="whisper",
        help="ASR backend. whisper matches video_to_dialogue_official.",
    )
    parser.add_argument("--asr-model", default="turbo", help="Whisper model name or local path.")
    parser.add_argument("--asr-device", default=None, help="ASR device, e.g. cpu or cuda.")
    parser.add_argument("--asr-compute-type", default="default", help="faster-whisper compute_type.")
    parser.add_argument("--asr-language", default="en", help="ASR language code; use empty string for auto-detect.")
    parser.add_argument("--asr-beam-size", type=int, default=5)
    parser.add_argument("--asr-vad-filter", action="store_true", default=True)
    parser.add_argument("--no-asr-vad-filter", dest="asr_vad_filter", action="store_false")
    parser.add_argument("--audio-cache-dir", type=Path, default=None)
    parser.add_argument(
        "--precomputed-asr-dir",
        type=Path,
        default=DEFAULT_PRECOMPUTED_ASR_DIR,
        help="Directory containing <video_stem>_transcription.json files from the official Whisper pipeline.",
    )
    parser.add_argument(
        "--no-asr-per-time-bucket",
        dest="asr_per_time_bucket",
        action="store_false",
        help=(
            "For asr_segment only: disable per-bucket ASR clips (default is on). When disabled, use one ASR "
            "pass per dialogue segment (may use full-video precomputed JSON) and slice transcript into time "
            "windows for memory leaves."
        ),
    )
    parser.add_argument(
        "--no-parallel-asr-video",
        dest="parallel_asr_video",
        action="store_false",
        help=(
            "When audio ASR is on, run video embedding and ASR sequentially (default is parallel for each "
            "non-empty segment). Use if you hit GPU OOM from LongVA and Whisper sharing one device."
        ),
    )
    parser.add_argument(
        "--audio-context-mode",
        choices=("none", "prompt", "memory", "both"),
        default="both",
        help="How to feed ASR text into inference.",
    )
    parser.add_argument(
        "--audio-max-context-chars",
        type=int,
        default=5000,
        help=(
            "Character-based fallback for prompt ASR truncation when token truncation is disabled; "
            "keeps the tail when exceeded."
        ),
    )
    parser.add_argument(
        "--audio-max-context-tokens",
        type=int,
        default=384,
        help=(
            "Maximum ASR tokens injected into the current prompt; keeps the tail. "
            "Set to 0 to use --audio-max-context-chars."
        ),
    )
    parser.add_argument(
        "--audio-memory-max-chars",
        type=int,
        default=1200,
        help="Maximum ASR characters written into retrievable text memory; keeps the tail when exceeded.",
    )
    parser.add_argument(
        "--audio-long-memory-max-chars",
        type=int,
        default=1200,
        help="Maximum ASR characters appended to each long-memory tree node; keeps the tail when exceeded.",
    )
    parser.add_argument(
        "--short-memory-subtitle-mode",
        choices=("none", "prompt"),
        default="none",
        help=(
            "Optional ASR subtitle ablation for short-term context. prompt injects the current turn transcript "
            "as a short-memory subtitle context even when --audio-context-mode is memory/none."
        ),
    )
    parser.add_argument(
        "--omni-long-memory-audio",
        action="store_true",
        default=True,
        help=(
            "For Qwen3-Omni backends, build long-memory leaves from unified visual+audio embeddings."
        ),
    )
    parser.add_argument(
        "--no-omni-long-memory-audio",
        dest="omni_long_memory_audio",
        action="store_false",
        help="Disable Qwen3-Omni audio embeddings in long-memory construction.",
    )
    parser.add_argument(
        "--omni-short-memory-audio",
        action="store_true",
        default=True,
        help="For Qwen3-Omni backends, include aligned native audio embeddings in short-term memory units.",
    )
    parser.add_argument(
        "--no-omni-short-memory-audio",
        dest="omni_short_memory_audio",
        action="store_false",
        help="Disable Qwen3-Omni native audio embeddings in short-term memory; use visual short memory instead.",
    )

    # Original StreamChat memory / decoding knobs.
    parser.add_argument("--chunk-size", type=int, default=40)
    parser.add_argument(
        "--memory-leaf-mode",
        choices=("visual_chunk", "asr_segment"),
        default="asr_segment",
        help=(
            "Lowest-level long-memory unit. visual_chunk uses fixed visual chunks; "
            "asr_segment splits the segment into --memory-leaf-time-chunks equal time windows, "
            "assigns sampled frames per window, and appends ASR for each window. "
            "By default, ASR is run on each window's audio clip (--no-asr-per-time-bucket uses one segment-level "
            "transcript instead). "
        ),
    )
    parser.add_argument(
        "--memory-leaf-time-chunks",
        type=int,
        default=5,
        help="For asr_segment: number of equal-duration time bins per video segment (default 5).",
    )
    parser.add_argument("--num-clusters", type=int, default=5)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--short-window", type=int, default=20)
    parser.add_argument("--remember-window", type=int, default=5)
    parser.add_argument("--tau", type=int, default=5)
    parser.add_argument("--compress-rate", type=int, default=1)
    parser.add_argument("--num-frames", type=int, default=4)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Base random seed. Each dialogue is re-seeded with this seed and its id, so the random parts of "
            "StreamChat (short-memory frame selection, k-means initialisation) do not depend on sharding or order."
        ),
    )
    parser.add_argument("--sample-rate", type=float, default=0.2)
    parser.add_argument(
        "--frame-selection-mode",
        choices=("uniform", "optical_flow"),
        default="uniform",
        help="Frame selection before visual encoding. optical_flow filters uniformly sampled candidates by motion.",
    )
    parser.add_argument("--optical-flow-threshold", type=float, default=0.35)
    parser.add_argument("--optical-flow-min-frames", type=int, default=0)
    parser.add_argument("--optical-flow-max-frames", type=int, default=0)
    parser.add_argument(
        "--memory-update-max-features",
        type=int,
        default=0,
        help=(
            "Optional online-latency budget for visual features passed into long-memory update. "
            "0 keeps the full feature bank. For asr_segment, the budget is distributed across ASR leaves."
        ),
    )
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--memory-search-top-k", type=int, default=1)
    parser.add_argument("--multi-modal-memory", action="store_true", default=True)
    parser.add_argument("--no-multi-modal-memory", dest="multi_modal_memory", action="store_false")
    parser.add_argument("--ppl", action="store_true")
    parser.add_argument(
        "--dialogue-context-mode",
        choices=("self", "gt", "none"),
        default="self",
        help=(
            "Controls only the prior QA text-memory context. self stores generated answers, "
            "gt stores reference answers, and none stores no prior QA turns. Video memory and "
            "ASR memory still follow the selected streaming/audio settings."
        ),
    )
    parser.add_argument(
        "--dialogue-context-manager",
        choices=("none", "selective"),
        default="none",
        help=(
            "For gt/self modes, summarize only retrieved prior QA text-memory context that is "
            "relevant to the current question before answering."
        ),
    )
    parser.add_argument("--dialogue-context-manager-max-new-tokens", type=int, default=128)
    parser.add_argument("--dialogue-context-manager-max-chars", type=int, default=1200)

    parser.add_argument("--selection-mode", choices=("any", "by_reward", "by_combined"), default="any")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--id", action="append", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--inference-policy",
        choices=("streamchat", "equal_sample"),
        default="streamchat",
        help="streamchat uses the original memory replay; equal_sample is a direct fixed-frame baseline.",
    )
    parser.add_argument(
        "--equal-sample-mode",
        choices=("vision", "vision_transcript", "omni"),
        default="vision",
        help="Input mode for --inference-policy equal_sample.",
    )
    parser.add_argument(
        "--equal-sample-transcript-mode",
        choices=("auto", "none", "precomputed"),
        default="auto",
        help=(
            "Transcript injection for --inference-policy equal_sample. auto: vision_transcript and omni "
            "inject precomputed ASR; none allows pure native-audio omni runs; "
            "precomputed injects aligned Whisper transcript snippets."
        ),
    )
    parser.add_argument(
        "--equal-sample-scope",
        choices=("prefix", "segment"),
        default="prefix",
        help="Sample either the observed prefix 0..turn_timestamp or the current effective segment.",
    )
    parser.add_argument(
        "--equal-sample-audio-window-sec",
        type=float,
        default=6.0,
        help="For equal_sample omni, encode this many seconds of native audio around each sampled frame.",
    )
    parser.add_argument(
        "--disable-visual-input",
        action="store_true",
        help=(
            "For ablations: do not sample/encode video frames. In equal_sample mode this "
            "falls back to text-only generation using question, optional transcript, and "
            "dialogue context manager output. In streamchat mode this builds an ASR-only "
            "text long-memory tree when --enable-audio-asr is set."
        ),
    )
    parser.add_argument(
        "--equal-sample-answer-frames",
        type=int,
        default=0,
        help=(
            "Optional final visual/audio budget for equal-sample baselines. "
            "0 feeds every sampled bin; positive values keep uniformly spaced bins for generation."
        ),
    )
    parser.add_argument(
        "--baseline-max-new-tokens",
        type=int,
        default=512,
        help="Maximum answer tokens for direct equal-sampling baselines.",
    )
    parser.add_argument(
        "--equal-sample-prompt-template",
        choices=("conversation", "native_chat_template"),
        default="conversation",
        help=(
            "Prompt template for equal-sample answer generation. The native option uses "
            "the tokenizer chat template with thinking disabled for Qwen models."
        ),
    )
    parser.add_argument(
        "--empty-answer-retry",
        choices=("none", "native_chat_template"),
        default="none",
        help=(
            "For Qwen equal-sample inference, retry a cleaned empty answer once with "
            "the model's native chat template. The initial generation is unchanged."
        ),
    )
    parser.add_argument(
        "--empty-answer-retry-max-new-tokens",
        type=int,
        default=256,
        help="Generation cap used only by the native-chat empty-answer retry.",
    )
    parser.set_defaults(asr_per_time_bucket=True, parallel_asr_video=True)
    return parser.parse_args()


def configure_hf_cache(cache_dir: Path, local_files_only: bool = False) -> None:
    cache_dir = cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(cache_dir / "hub")
    os.environ["TRANSFORMERS_CACHE"] = str(cache_dir / "transformers")
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_dir / "datasets"))
    if local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def resolve_hf_snapshot(model_id_or_path: str, cache_dir: Path, local_files_only: bool) -> str:
    """Resolve a Hugging Face repo id to a local snapshot path when offline mode is requested."""
    model_id_or_path = os.path.expanduser(model_id_or_path)
    model_path = Path(model_id_or_path)
    if model_path.exists():
        snapshots_dir = model_path / "snapshots"
        if model_path.name.startswith("models--") and snapshots_dir.exists():
            snapshots = sorted(
                (path for path in snapshots_dir.iterdir() if path.is_dir()),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            if snapshots:
                snapshot = snapshots[0].resolve()
                print(f"[HF] using local snapshot for {model_id_or_path}: {snapshot}")
                return str(snapshot)
        return str(model_path.resolve())

    if "/" not in model_id_or_path:
        return model_id_or_path

    repo_cache_name = "models--" + model_id_or_path.replace("/", "--")
    candidates = [
        cache_dir.expanduser().resolve() / "hub" / repo_cache_name,
        cache_dir.expanduser().resolve() / repo_cache_name,
    ]

    for repo_cache_dir in candidates:
        snapshots_dir = repo_cache_dir / "snapshots"
        if not snapshots_dir.exists():
            continue
        snapshots = sorted(
            (path for path in snapshots_dir.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if snapshots:
            snapshot = snapshots[0].resolve()
            print(f"[HF] using local snapshot for {model_id_or_path}: {snapshot}")
            return str(snapshot)

    if local_files_only and os.environ.get("HF_STRICT_LOCAL_SNAPSHOT") == "1":
        searched = ", ".join(str(path / "snapshots") for path in candidates)
        raise RuntimeError(
            f"Local snapshot not found for {model_id_or_path}. "
            f"Searched: {searched}. Disable --hf-local-files-only to allow download."
        )
    if local_files_only:
        searched = ", ".join(str(path / "snapshots") for path in candidates)
        print(
            f"[HF] local snapshot not found for {model_id_or_path}; "
            f"falling back to repo id with local_files_only=True. Searched: {searched}"
        )

    return model_id_or_path


def load_json(path: Path) -> Any:
    with path.expanduser().open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def run_paths(output_root: Path, run_name: Optional[str]) -> Dict[str, Path]:
    name = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root.expanduser().resolve() / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return {
        "run_dir": run_dir,
        "predictions_jsonl": run_dir / "predictions.jsonl",
        "predictions_json": run_dir / "predictions.json",
        "skipped_json": run_dir / "skipped.json",
        "summary_json": run_dir / "summary.json",
        "config_json": run_dir / "run_config.json",
        "memory_dir": run_dir / "memory_bank",
        "audio_cache_dir": run_dir / "asr_cache",
        "streamchat_turn_file": run_dir / "streamchat_turn_outputs.json",
    }


def load_dataset(args: argparse.Namespace) -> List[Dict[str, Any]]:
    rows = load_json(args.dataset)
    if not isinstance(rows, list):
        raise ValueError(f"Dataset must be a list: {args.dataset}")
    ids = set(args.id or [])
    selected: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if args.selection_mode != "any" and args.selection_mode not in (row.get("selection_modes") or []):
            continue
        if ids and row.get("id") not in ids and row.get("video_id") not in ids:
            continue
        if isinstance(row.get("dialogue"), list) and row["dialogue"]:
            selected.append(row)
    if args.start:
        selected = selected[args.start :]
    if args.limit is not None:
        selected = selected[: args.limit]
    return selected


def normalize_video_map(path: Optional[Path], video_root: Optional[Path]) -> Dict[str, Path]:
    if path is None:
        return {}
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise ValueError(f"--video-map must be a JSON object: {path}")
    base = video_root.expanduser().resolve() if video_root else path.parent.resolve()
    out: Dict[str, Path] = {}
    for key, value in raw.items():
        p = Path(str(value)).expanduser()
        out[str(key)] = p if p.is_absolute() else base / p
    return out


def iter_video_files(root: Path) -> Iterable[Path]:
    for dirpath, _, filenames in os.walk(root):
        for filename in filenames:
            p = Path(dirpath) / filename
            if p.suffix.lower() in VIDEO_EXTENSIONS:
                yield p


def build_video_index(video_root: Optional[Path]) -> Dict[str, Path]:
    if video_root is None:
        return {}
    root = video_root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"--video-root does not exist: {root}")
    index: Dict[str, Path] = {}
    for path in iter_video_files(root):
        index.setdefault(path.stem, path)
        index.setdefault(path.name, path)
    return index


def resolve_video_path(
    video_id: str,
    video_map: Dict[str, Path],
    video_index: Dict[str, Path],
    video_root: Optional[Path],
) -> Optional[Path]:
    mapped = video_map.get(video_id)
    if mapped and mapped.exists():
        return mapped.resolve()
    raw = Path(video_id).expanduser()
    if raw.exists():
        return raw.resolve()
    if video_root is not None:
        root = video_root.expanduser().resolve()
        direct = root / video_id
        if direct.exists():
            return direct.resolve()
        for ext in VIDEO_EXTENSIONS:
            candidate = root / f"{video_id}{ext}"
            if candidate.exists():
                return candidate.resolve()
    return video_index.get(video_id)


def coerce_time(value: Any) -> Optional[float]:
    try:
        t = float(value)
    except (TypeError, ValueError):
        return None
    return t if t >= 0 else None


def build_turn_segments(time_line: List[float], dataset_id: str) -> List[Tuple[float, float, bool]]:
    """Map turn timestamps to covered video ranges.

    Consecutive turns may share the same timestamp when they ask follow-up
    questions about the same video span. In that case, reuse the previous
    non-empty span instead of creating a zero-length segment.
    """
    segments: List[Tuple[float, float, bool]] = []
    last_timestamp = 0.0
    last_non_empty_segment: Optional[Tuple[float, float]] = None

    for turn_idx, timestamp in enumerate(time_line, 1):
        current_timestamp = float(timestamp)
        if current_timestamp < last_timestamp and not math.isclose(
            current_timestamp, last_timestamp, abs_tol=1e-6
        ):
            raise RuntimeError(
                f"Timestamp moved backwards in dialogue {dataset_id} at turn {turn_idx}: "
                f"{current_timestamp} < {last_timestamp}"
            )

        if math.isclose(current_timestamp, last_timestamp, abs_tol=1e-6):
            if last_non_empty_segment is None:
                segments.append((last_timestamp, current_timestamp, False))
            else:
                start_t, end_t = last_non_empty_segment
                segments.append((start_t, end_t, True))
            continue

        start_t = last_timestamp
        end_t = current_timestamp
        segments.append((start_t, end_t, False))
        last_non_empty_segment = (start_t, end_t)
        last_timestamp = current_timestamp

    return segments


def safe_dialogue_id(row: Dict[str, Any]) -> str:
    dataset_id = str(row.get("id") or row.get("video_id") or "unknown")
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in dataset_id)[:180]


def sample_equal_frame_images(
    cap: cv2.VideoCapture,
    total_frames: int,
    frame_rate: float,
    start_t: float,
    end_t: float,
    num_frames: int,
) -> Tuple[List[Any], List[float], List[int], List[Tuple[float, float]]]:
    start_frame = max(0, min(total_frames - 1, int(start_t * frame_rate)))
    end_frame = max(start_frame + 1, min(total_frames, int(end_t * frame_rate)))
    frame_count = max(1, end_frame - start_frame)
    sample_count = max(1, min(int(num_frames), frame_count))
    frame_indices = [
        min(total_frames - 1, int(start_frame + i * frame_count / sample_count))
        for i in range(sample_count)
    ]
    duration = max(0.0, float(end_t) - float(start_t))
    sample_windows = [
        (
            float(start_t) + i * duration / sample_count,
            float(start_t) + (i + 1) * duration / sample_count,
        )
        for i in range(sample_count)
    ]

    images: List[Any] = []
    timestamps: List[float] = []
    kept_indices: List[int] = []
    kept_windows: List[Tuple[float, float]] = []
    for frame_index, sample_window in zip(frame_indices, sample_windows):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        if not ret:
            continue
        current_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        from PIL import Image

        images.append(Image.fromarray(current_frame))
        timestamps.append(float(frame_index) / float(frame_rate or 1))
        kept_indices.append(frame_index)
        kept_windows.append(sample_window)
    return images, timestamps, kept_indices, kept_windows


def flatten_memory_feature(feature: torch.Tensor) -> torch.Tensor:
    if feature.ndim == 3:
        return feature.reshape(-1, feature.shape[-1])
    if feature.ndim == 2:
        return feature
    if feature.ndim == 1:
        return feature.unsqueeze(0)
    return feature.reshape(-1, feature.shape[-1])


def merge_direct_features(
    features: List[torch.Tensor],
    fallback_modality: str = "video",
    include_modalities: bool = False,
    max_tokens: int = 0,
) -> Optional[Any]:
    if not features:
        return None
    flat = [flatten_memory_feature(feature) for feature in features if feature is not None and feature.numel() > 0]
    if not flat:
        return None
    merged = torch.cat(flat, dim=0)
    if not include_modalities:
        if max_tokens > 0 and merged.shape[0] > max_tokens:
            cap_indices = torch.linspace(0, merged.shape[0] - 1, steps=max_tokens, dtype=torch.long)
            merged = merged.index_select(0, cap_indices)
        return merged
    spans = streamchat.merge_memory_modality_spans(features, fallback_modality=fallback_modality)
    if max_tokens > 0 and merged.shape[0] > max_tokens:
        cap_indices = torch.linspace(0, merged.shape[0] - 1, steps=max_tokens, dtype=torch.long)
        labels: List[str] = []
        for span in spans or []:
            modality = str(span.get("modality", fallback_modality) or fallback_modality)
            length = int(span.get("length", 0) or 0)
            if length > 0:
                labels.extend([modality] * length)
        total_tokens = int(merged.shape[0])
        if len(labels) < total_tokens:
            labels.extend([fallback_modality] * (total_tokens - len(labels)))
        labels = labels[:total_tokens]
        selected_labels = [labels[int(idx)] for idx in cap_indices.detach().cpu().tolist()]
        capped_spans: List[Dict[str, Any]] = []
        for label in selected_labels:
            if capped_spans and capped_spans[-1]["modality"] == label:
                capped_spans[-1]["length"] += 1
            else:
                capped_spans.append({"modality": label, "length": 1})
        merged = merged.index_select(0, cap_indices)
        spans = capped_spans
    if spans:
        return {"embeddings": merged, "modalities": spans}
    return merged


def evenly_sample_items(items: List[Any], max_items: int) -> List[Any]:
    if max_items <= 0 or len(items) <= max_items:
        return list(items)
    if max_items == 1:
        return [items[len(items) // 2]]
    indices = [
        min(len(items) - 1, int(round(i * (len(items) - 1) / (max_items - 1))))
        for i in range(max_items)
    ]
    return [items[idx] for idx in sorted(set(indices))]


def cap_memory_update_features(
    feature_bank: List[Any],
    memory_leaf_feature_chunks: Optional[List[List[Any]]],
    short_memory_source: Optional[List[Any]],
    max_features: int,
) -> Tuple[List[Any], Optional[List[List[Any]]], Optional[List[Any]], Dict[str, Any]]:
    """Limit visual features used by the expensive memory summarization stage."""
    stats: Dict[str, Any] = {
        "enabled": max_features > 0,
        "old_features": len(feature_bank),
        "new_features": len(feature_bank),
        "old_leaf_features": None,
        "new_leaf_features": None,
    }
    if max_features <= 0 or len(feature_bank) <= max_features:
        return feature_bank, memory_leaf_feature_chunks, short_memory_source, stats

    if memory_leaf_feature_chunks:
        old_leaf_counts = [len(chunk) for chunk in memory_leaf_feature_chunks]
        total_leaf_features = sum(old_leaf_counts)
        if total_leaf_features <= max_features:
            capped_feature_bank = list(feature_bank)
            capped_leaf_chunks = memory_leaf_feature_chunks
        else:
            nonempty_chunks = [idx for idx, count in enumerate(old_leaf_counts) if count > 0]
            budgets = [0 for _ in old_leaf_counts]
            if max_features >= len(nonempty_chunks):
                for idx in nonempty_chunks:
                    proportional = max_features * old_leaf_counts[idx] / max(total_leaf_features, 1)
                    budgets[idx] = max(1, int(math.floor(proportional)))
                while sum(budgets) > max_features:
                    candidates = [idx for idx in nonempty_chunks if budgets[idx] > 1]
                    if not candidates:
                        break
                    idx = max(candidates, key=lambda item: budgets[item])
                    budgets[idx] -= 1
                while sum(budgets) < max_features:
                    candidates = [idx for idx in nonempty_chunks if budgets[idx] < old_leaf_counts[idx]]
                    if not candidates:
                        break
                    idx = max(candidates, key=lambda item: old_leaf_counts[item] - budgets[item])
                    budgets[idx] += 1
            else:
                selected = sorted(nonempty_chunks, key=lambda idx: old_leaf_counts[idx], reverse=True)[:max_features]
                for idx in selected:
                    budgets[idx] = 1

            capped_leaf_chunks = [
                evenly_sample_items(list(chunk), budgets[idx]) if budgets[idx] > 0 else []
                for idx, chunk in enumerate(memory_leaf_feature_chunks)
            ]
            capped_feature_bank = [feature for chunk in capped_leaf_chunks for feature in chunk]
        stats["old_leaf_features"] = old_leaf_counts
        stats["new_leaf_features"] = [len(chunk) for chunk in capped_leaf_chunks]
    else:
        capped_feature_bank = evenly_sample_items(list(feature_bank), max_features)
        capped_leaf_chunks = None

    capped_short_memory_source = short_memory_source
    if short_memory_source and len(short_memory_source) > max_features:
        capped_short_memory_source = evenly_sample_items(list(short_memory_source), max_features)

    stats["new_features"] = len(capped_feature_bank)
    return capped_feature_bank, capped_leaf_chunks, capped_short_memory_source, stats


def build_equal_sample_prompt(
    question: str,
    transcript: str,
    args: argparse.Namespace,
    backend_adapter: ModelBackendAdapter,
    model: Any,
) -> str:
    prompt_question = question
    if transcript:
        prompt_question = (
            "Transcript from the sampled video time range:\n"
            f"{transcript}\n\n"
            "Use the transcript only when it helps answer the visual question.\n"
            f"Question: {question}"
        )
    image_token = backend_adapter.get_prompt_image_token()
    if backend_adapter.supports_mm_start_end(model):
        qs = f"{streamchat.DEFAULT_IM_START_TOKEN}{streamchat.DEFAULT_IMAGE_TOKEN}{streamchat.DEFAULT_IM_END_TOKEN}\n{prompt_question}"
    elif image_token == streamchat.DEFAULT_IMAGE_TOKEN:
        qs = f"{streamchat.DEFAULT_IMAGE_TOKEN}\n{prompt_question}"
    else:
        qs = f"{image_token}\n{prompt_question}"
    conv = streamchat.conv_templates[args.conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def build_equal_sample_native_chat_prompt(
    question: str,
    transcript: str,
    backend_adapter: ModelBackendAdapter,
    model: Any,
    tokenizer: Any,
) -> str:
    prompt_question = question
    if transcript:
        prompt_question = (
            "Transcript from the sampled video time range:\n"
            f"{transcript}\n\n"
            "Use the transcript only when it helps answer the visual question.\n"
            f"Question: {question}"
        )
    image_token = backend_adapter.get_prompt_image_token()
    if backend_adapter.supports_mm_start_end(model):
        user_text = (
            f"{streamchat.DEFAULT_IM_START_TOKEN}{streamchat.DEFAULT_IMAGE_TOKEN}"
            f"{streamchat.DEFAULT_IM_END_TOKEN}\n{prompt_question}"
        )
    elif image_token == streamchat.DEFAULT_IMAGE_TOKEN:
        user_text = f"{streamchat.DEFAULT_IMAGE_TOKEN}\n{prompt_question}"
    else:
        user_text = f"{image_token}\n{prompt_question}"

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": user_text},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def build_text_only_equal_sample_prompt(
    question: str,
    transcript: str,
    args: argparse.Namespace,
) -> str:
    prompt_question = question
    if transcript:
        prompt_question = (
            "Transcript from the sampled video time range:\n"
            f"{transcript}\n\n"
            "Use the transcript only when it helps answer the question.\n"
            f"Question: {question}"
        )
    conv = streamchat.conv_templates[args.conv_mode].copy()
    conv.append_message(conv.roles[0], prompt_question)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def build_timestamp_audio_windows(
    timestamps: List[float],
    sample_start: float,
    sample_end: float,
    args: argparse.Namespace,
) -> List[Tuple[float, float]]:
    lower = max(0.0, float(sample_start))
    upper = max(lower + 0.1, float(sample_end))
    half_window = max(0.1, float(args.equal_sample_audio_window_sec) / 2.0)
    windows: List[Tuple[float, float]] = []
    for timestamp in timestamps:
        center = min(max(float(timestamp), lower), upper)
        start_t = max(lower, center - half_window)
        end_t = min(upper, center + half_window)
        if end_t <= start_t:
            end_t = min(upper, start_t + 0.1)
        if end_t <= start_t:
            start_t = max(0.0, end_t - 0.1)
        windows.append((start_t, end_t))
    return windows


def build_aligned_transcript_context(
    video_path: Path,
    timestamps: List[float],
    windows: List[Tuple[float, float]],
    args: argparse.Namespace,
    sample_start: Optional[float] = None,
    sample_end: Optional[float] = None,
) -> Dict[str, Any]:
    snippets: List[Dict[str, Any]] = []
    text_lines: List[str] = []
    all_segments: List[Dict[str, Any]] = []

    if sample_start is None:
        sample_start = min((float(window[0]) for window in windows), default=0.0)
    if sample_end is None:
        sample_end = max((float(window[1]) for window in windows), default=float(sample_start) + 0.1)
    audio_windows = build_timestamp_audio_windows(timestamps, float(sample_start), float(sample_end), args)

    for idx, timestamp in enumerate(timestamps):
        if idx < len(audio_windows):
            start_t, end_t = audio_windows[idx]
        else:
            start_t, end_t = build_timestamp_audio_windows([float(timestamp)], float(sample_start), float(sample_end), args)[0]
        payload = slice_precomputed_asr(video_path, start_t, end_t, args)
        text = str((payload or {}).get("text") or "").strip()
        segments = (payload or {}).get("segments") or []
        snippets.append(
            {
                "frame_index": idx,
                "timestamp": float(timestamp),
                "start": start_t,
                "end": end_t,
                "source_window": list(windows[idx]) if idx < len(windows) else None,
                "text": text,
                "segments": segments,
            }
        )
        all_segments.extend(segment for segment in segments if isinstance(segment, dict))
        if text:
            text_lines.append(f"Frame {idx + 1} @ {float(timestamp):.2f}s ({start_t:.2f}-{end_t:.2f}s): {text}")
        else:
            text_lines.append(f"Frame {idx + 1} @ {float(timestamp):.2f}s ({start_t:.2f}-{end_t:.2f}s): [no transcript]")

    context = "Aligned transcript snippets for the uniformly sampled frame time bins:\n" + "\n".join(text_lines)
    return {
        "text": context,
        "snippets": snippets,
        "segments": all_segments,
        "window_mode": "per_timestamp_fixed_window",
        "audio_windows": audio_windows,
    }


def uniform_index_budget(total_count: int, budget: int) -> List[int]:
    if total_count <= 0:
        return []
    if budget <= 0 or budget >= total_count:
        return list(range(total_count))
    if budget == 1:
        return [total_count // 2]
    return [min(total_count - 1, int(round(i * (total_count - 1) / (budget - 1)))) for i in range(budget)]


def encode_equal_sample_visual_memory(
    images: List[Any],
    models: Dict[str, Any],
    args: argparse.Namespace,
) -> List[torch.Tensor]:
    backend_adapter: ModelBackendAdapter = models["backend_adapter"]
    batch_size = max(1, int(os.environ.get("STREAMCHAT_EQUAL_SAMPLE_IMAGE_BATCH", "8")))
    features: List[torch.Tensor] = []
    for start in range(0, len(images), batch_size):
        batch_features = backend_adapter.encode_frames(
            images[start : start + batch_size],
            models["image_processor"],
            models["model"],
            args.main_device,
        )
        features.extend(feature.detach().to("cpu") for feature in batch_features)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return features


def build_equal_sample_omni_memory(
    video_path: Path,
    images: List[Any],
    timestamps: List[float],
    models: Dict[str, Any],
    args: argparse.Namespace,
    paths: Dict[str, Path],
) -> Optional[Any]:
    backend_adapter: ModelBackendAdapter = models["backend_adapter"]
    visual_features = encode_equal_sample_visual_memory(images, models, args)
    features: List[torch.Tensor] = []
    half_window = max(0.1, float(args.equal_sample_audio_window_sec) / 2.0)

    for idx, visual_feature in enumerate(visual_features):
        unit_features = [flatten_memory_feature(visual_feature).detach().cpu()]
        spans = [{"modality": "video", "length": streamchat.memory_token_length(visual_feature)}]
        timestamp = timestamps[min(idx, len(timestamps) - 1)] if timestamps else 0.0
        audio_path = extract_audio_clip_for_memory(
            video_path,
            max(0.0, timestamp - half_window),
            timestamp + half_window,
            args,
            paths,
            f"equal_sample_omni_{idx}",
        )
        if audio_path is not None:
            try:
                audio_feature = backend_adapter.encode_audio_file(
                    audio_path,
                    models["image_processor"],
                    models["model"],
                    args.main_device,
                )
            except Exception as exc:
                print(f"[equal_sample][omni] audio encoding failed at {timestamp:.2f}s: {exc}")
                audio_feature = None
            if audio_feature is not None and audio_feature.numel() > 0:
                audio_feature = compress_audio_feature_span(
                    flatten_memory_feature(audio_feature).detach().cpu(),
                    max(1, int(os.environ.get("STREAMCHAT_QWEN_OMNI_AUDIO_TOKENS_PER_VISUAL_FRAME", "2") or "2")),
                )
                unit_features.append(audio_feature)
                spans.append({"modality": "audio", "length": streamchat.memory_token_length(audio_feature)})
        unit = torch.cat(unit_features, dim=0)
        streamchat.set_memory_modality_spans(unit, spans)
        features.append(unit)
    direct_memory_max_tokens = int(os.environ.get("STREAMCHAT_EQUAL_SAMPLE_MEMORY_MAX_TOKENS", "0") or "0")
    return merge_direct_features(
        features,
        fallback_modality="video",
        include_modalities=True,
        max_tokens=max(0, direct_memory_max_tokens),
    )


def save_equal_sample_images(
    images: List[Any],
    timestamps: List[float],
    dataset_id: str,
    turn_id: Any,
    paths: Dict[str, Path],
) -> List[Path]:
    safe_id = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(dataset_id))[:120]
    frame_dir = paths["audio_cache_dir"] / "equal_sample_frames" / safe_id / f"turn_{turn_id}"
    frame_dir.mkdir(parents=True, exist_ok=True)
    image_paths: List[Path] = []
    for idx, image in enumerate(images):
        timestamp = timestamps[min(idx, len(timestamps) - 1)] if timestamps else 0.0
        image_path = frame_dir / f"frame_{idx:02d}_{timestamp:.2f}.jpg"
        image.save(image_path, quality=90)
        image_paths.append(image_path)
    return image_paths


def build_equal_sample_audio_clips(
    video_path: Path,
    windows: List[Tuple[float, float]],
    args: argparse.Namespace,
    paths: Dict[str, Path],
) -> List[Path]:
    audio_paths: List[Path] = []
    for idx, (start_t, end_t) in enumerate(windows):
        audio_path = extract_audio_clip_for_memory(
            video_path,
            max(0.0, float(start_t)),
            float(end_t),
            args,
            paths,
            f"equal_sample_raw_omni_{idx}",
        )
        if audio_path is not None:
            audio_paths.append(audio_path)
    return audio_paths


def build_raw_omni_equal_sample_prompt(
    question: str,
    sample_start: float,
    sample_end: float,
    transcript: str = "",
) -> str:
    transcript = str(transcript or "").strip()
    transcript_block = ""
    if transcript:
        transcript_block = (
            "Transcript from the sampled video time range:\n"
            f"{transcript}\n\n"
            "Use the transcript only when it helps answer the question.\n"
        )
    force_concise_answer = os.environ.get("STREAMCHAT_RAW_OMNI_FORCE_CONCISE_ANSWER", "0").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    answer_constraint = ""
    if force_concise_answer:
        answer_constraint = (
            "Do not output reasoning, analysis, self-checks, or thinking. "
            "Output only one concise final answer sentence. "
            "Never return an empty answer; if the evidence is incomplete, give the best concise answer supported by the sampled evidence. "
        )
    return (
        "You are given uniformly sampled video frames and audio clips from matching time bins between "
        f"{sample_start:.2f}s to {sample_end:.2f}s of the video. "
        "Use the visual, audio, and transcript evidence when relevant, and answer the question directly. "
        f"{answer_constraint}\n"
        f"{transcript_block}"
        f"Question: {question}"
    )


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("dataset_id"):
                out.add(str(item["dataset_id"]))
    return out


def get_audio_cache_dir(args: argparse.Namespace, paths: Dict[str, Path]) -> Path:
    cache_dir = args.audio_cache_dir or paths["audio_cache_dir"]
    cache_dir = cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "clips").mkdir(parents=True, exist_ok=True)
    return cache_dir


def audio_cache_key(video_path: Path, start_t: float, end_t: float, asr_backend: str, asr_model: str) -> str:
    raw = f"{video_path.resolve()}|{start_t:.3f}|{end_t:.3f}|{asr_backend}|{asr_model}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()
    return f"{video_path.stem}_{start_t:.2f}_{end_t:.2f}_{digest[:12]}".replace("/", "_")


def load_asr_model(args: argparse.Namespace):
    if not args.enable_audio_asr:
        return None
    if args.asr_backend == "whisper":
        try:
            import whisper
        except ImportError as exc:
            raise RuntimeError(
                "Audio ASR requires openai-whisper for --asr-backend whisper. "
                "This matches video_to_dialogue_official/extract_speech_whisper.py."
            ) from exc
        device = args.asr_device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        download_root = args.cache_dir.expanduser().resolve() / "whisper"
        download_root.mkdir(parents=True, exist_ok=True)
        print(f"Initialize Whisper ASR model on {device}: {args.asr_model}")
        return whisper.load_model(args.asr_model, device=device, download_root=str(download_root))

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Audio ASR requires faster-whisper for --asr-backend faster-whisper."
        ) from exc

    download_root = args.cache_dir.expanduser().resolve() / "faster_whisper"
    download_root.mkdir(parents=True, exist_ok=True)
    device = args.asr_device or "auto"
    print(f"Initialize faster-whisper ASR model on {device}: {args.asr_model}")
    return WhisperModel(
        args.asr_model,
        device=device,
        compute_type=args.asr_compute_type,
        download_root=str(download_root),
    )


def run_asr_on_audio(audio_path: Path, start_t: float, args: argparse.Namespace, asr_model: Any) -> Dict[str, Any]:
    language = args.asr_language.strip() or None
    if args.asr_backend == "whisper":
        result = asr_model.transcribe(
            str(audio_path),
            language=language,
            verbose=False,
            task="transcribe",
        )
        segments = [
            {
                "start": round(start_t + float(segment["start"]), 3),
                "end": round(start_t + float(segment["end"]), 3),
                "text": str(segment["text"]).strip(),
            }
            for segment in result.get("segments", [])
            if str(segment.get("text", "")).strip()
        ]
        return {
            "text": str(result.get("text", "")).strip(),
            "segments": segments,
            "language": result.get("language", language),
        }

    whisper_segments, info = asr_model.transcribe(
        str(audio_path),
        beam_size=args.asr_beam_size,
        vad_filter=args.asr_vad_filter,
        language=language,
    )
    segments: List[Dict[str, Any]] = []
    texts: List[str] = []
    for segment in whisper_segments:
        text = segment.text.strip()
        if not text:
            continue
        texts.append(text)
        segments.append(
            {
                "start": round(start_t + float(segment.start), 3),
                "end": round(start_t + float(segment.end), 3),
                "text": text,
            }
        )
    return {
        "text": " ".join(texts).strip(),
        "segments": segments,
        "language": getattr(info, "language", language),
        "language_probability": getattr(info, "language_probability", None),
    }


def find_precomputed_asr_path(video_path: Path, args: argparse.Namespace) -> Optional[Path]:
    asr_dir = args.precomputed_asr_dir
    if asr_dir is None:
        return None
    asr_dir = asr_dir.expanduser().resolve()
    if not asr_dir.exists():
        return None

    candidates = [
        asr_dir / f"{video_path.stem}_transcription.json",
        asr_dir / f"{video_path.name}_transcription.json",
    ]
    return next((candidate for candidate in candidates if candidate.exists()), None)


def slice_precomputed_asr(video_path: Path, start_t: float, end_t: float, args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    transcript_path = find_precomputed_asr_path(video_path, args)
    if transcript_path is None:
        return None

    raw = load_json(transcript_path)
    raw_segments = raw.get("segments") if isinstance(raw, dict) else None
    if not isinstance(raw_segments, list):
        return None

    selected: List[Dict[str, Any]] = []
    texts: List[str] = []
    for segment in raw_segments:
        if not isinstance(segment, dict):
            continue
        seg_start = coerce_time(segment.get("start"))
        seg_end = coerce_time(segment.get("end"))
        text = str(segment.get("text") or "").strip()
        if seg_start is None or seg_end is None or not text:
            continue
        if seg_end <= start_t or seg_start >= end_t:
            continue
        selected.append({"start": seg_start, "end": seg_end, "text": text})
        texts.append(text)

    return {
        "enabled": True,
        "text": " ".join(texts).strip(),
        "segments": selected,
        "start": start_t,
        "end": end_t,
        "duration_sec": round(max(0.0, end_t - start_t), 3),
        "language": raw.get("language"),
        "asr_backend": "precomputed-whisper",
        "asr_model": args.asr_model,
        "source_transcript_path": str(transcript_path),
        "from_precomputed": True,
    }


def iter_equal_time_bins(segment_start: float, segment_end: float, num_chunks: int) -> List[Tuple[float, float]]:
    """Return ``num_chunks`` half-open time windows covering [segment_start, segment_end]."""
    if segment_end <= segment_start or num_chunks <= 0:
        return []
    duration = segment_end - segment_start
    bins: List[Tuple[float, float]] = []
    for chunk_idx in range(num_chunks):
        c_start = segment_start + duration * chunk_idx / num_chunks
        c_end = segment_start + duration * (chunk_idx + 1) / num_chunks
        bins.append((c_start, c_end))
    return bins


def merge_time_bucket_asr_payloads(
    bucket_payloads: List[Dict[str, Any]],
    segment_start: float,
    segment_end: float,
) -> Dict[str, Any]:
    """Merge per-bucket ASR dicts into one audio_context for the dialogue segment."""
    if not bucket_payloads:
        return {
            "enabled": True,
            "text": "",
            "segments": [],
            "start": segment_start,
            "end": segment_end,
            "duration_sec": round(max(0.0, segment_end - segment_start), 3),
            "reused": False,
        }

    all_segments: List[Dict[str, Any]] = []
    text_parts: List[str] = []
    errors: List[str] = []
    languages: List[Any] = []
    backends: List[str] = []

    for payload in bucket_payloads:
        piece = str(payload.get("text") or "").strip()
        if piece:
            text_parts.append(piece)
        for segment in payload.get("segments") or []:
            if isinstance(segment, dict):
                all_segments.append(segment)
        err = payload.get("error")
        if err:
            errors.append(str(err))
        if payload.get("language") is not None:
            languages.append(payload.get("language"))
        b = payload.get("asr_backend")
        if b:
            backends.append(str(b))

    def seg_sort_key(seg: Dict[str, Any]) -> float:
        s = coerce_time(seg.get("start"))
        return s if s is not None else 0.0

    all_segments.sort(key=seg_sort_key)

    merged = {
        "enabled": True,
        "text": " ".join(text_parts).strip(),
        "segments": all_segments,
        "start": segment_start,
        "end": segment_end,
        "duration_sec": round(max(0.0, segment_end - segment_start), 3),
        "language": languages[0] if languages else None,
        "language_probability": bucket_payloads[0].get("language_probability"),
        "asr_backend": backends[0] if backends and len(set(backends)) <= 1 else "mixed",
        "asr_model": bucket_payloads[0].get("asr_model"),
        "from_streaming_time_buckets": True,
        "num_time_buckets": len(bucket_payloads),
        "reused": False,
    }
    if errors:
        merged["bucket_errors"] = errors
    return merged


def transcribe_segment_time_buckets(
    video_path: Path,
    segment_start: float,
    segment_end: float,
    args: argparse.Namespace,
    paths: Dict[str, Path],
    asr_model: Any,
) -> Dict[str, Any]:
    """Run ASR once per equal-duration time bin (streaming clips), then merge."""
    num_buckets = max(1, int(args.memory_leaf_time_chunks))
    bins = iter_equal_time_bins(segment_start, segment_end, num_buckets)
    if not bins:
        return transcribe_segment(
            video_path,
            segment_start,
            segment_end,
            args,
            paths,
            asr_model,
            allow_precomputed=False,
        )
    payloads: List[Dict[str, Any]] = []
    for c_start, c_end in bins:
        payloads.append(
            transcribe_segment(
                video_path,
                c_start,
                c_end,
                args,
                paths,
                asr_model,
                allow_precomputed=False,
            )
        )
    return merge_time_bucket_asr_payloads(payloads, segment_start, segment_end)


def transcribe_segment(
    video_path: Path,
    start_t: float,
    end_t: float,
    args: argparse.Namespace,
    paths: Dict[str, Path],
    asr_model: Any,
    allow_precomputed: bool = True,
) -> Dict[str, Any]:
    if not args.enable_audio_asr:
        return {"enabled": False, "text": "", "segments": []}
    if end_t <= start_t:
        return {
            "enabled": True,
            "text": "",
            "segments": [],
            "start": start_t,
            "end": end_t,
            "duration_sec": 0.0,
            "reused": False,
        }

    if allow_precomputed:
        precomputed = slice_precomputed_asr(video_path, start_t, end_t, args)
    else:
        precomputed = None
    if precomputed is not None:
        print(
            f"[ASR] precomputed {start_t:.2f}->{end_t:.2f}s "
            f"segments={len(precomputed.get('segments', []))} chars={len(precomputed.get('text', ''))}"
        )
        return precomputed

    if asr_model is None:
        raise RuntimeError(f"No precomputed ASR found for {video_path.name}, and no live ASR model is loaded.")

    cache_dir = get_audio_cache_dir(args, paths)
    key = audio_cache_key(video_path, start_t, end_t, args.asr_backend, args.asr_model)
    cache_path = cache_dir / f"{key}.json"
    if cache_path.exists():
        cached = load_json(cache_path)
        if isinstance(cached, dict):
            cached["cache_path"] = str(cache_path)
            cached["from_cache"] = True
            return cached

    audio_path = cache_dir / "clips" / f"{key}.wav"
    ffmpeg_cmd = [
        get_ffmpeg_binary(),
        "-y",
        "-nostdin",
        "-loglevel",
        "error",
        "-ss",
        f"{start_t:.3f}",
        "-to",
        f"{end_t:.3f}",
        "-i",
        str(resolve_audio_source_for_clip(video_path)),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(audio_path),
    ]
    extracted = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, check=False)
    if extracted.returncode != 0:
        payload = {
            "enabled": True,
            "text": "",
            "segments": [],
            "start": start_t,
            "end": end_t,
            "duration_sec": round(end_t - start_t, 3),
            "error": extracted.stderr.strip() or "ffmpeg audio extraction failed",
            "cache_path": str(cache_path),
            "audio_path": str(audio_path),
            "from_cache": False,
        }
        write_json(cache_path, payload)
        print(f"[ASR] audio extraction failed for {video_path}: {payload['error']}")
        return payload

    asr_result = run_asr_on_audio(audio_path, start_t, args, asr_model)

    payload = {
        "enabled": True,
        "text": asr_result.get("text", ""),
        "segments": asr_result.get("segments", []),
        "start": start_t,
        "end": end_t,
        "duration_sec": round(end_t - start_t, 3),
        "language": asr_result.get("language"),
        "language_probability": asr_result.get("language_probability"),
        "asr_backend": args.asr_backend,
        "asr_model": args.asr_model,
        "cache_path": str(cache_path),
        "audio_path": str(audio_path),
        "from_cache": False,
    }
    write_json(cache_path, payload)
    print(f"[ASR] {start_t:.2f}->{end_t:.2f}s chars={len(payload['text'])}")
    return payload


def build_audio_augmented_question(
    question: str,
    audio_context: Dict[str, Any],
    mode: str,
    tokenizer: Any = None,
) -> str:
    transcript = str(audio_context.get("text") or "").strip()
    if mode not in {"prompt", "both"} or not transcript:
        return question
    max_context_tokens = int(audio_context.get("max_context_tokens", 0) or 0)
    if tokenizer is not None and max_context_tokens > 0:
        transcript = tail_tokens(transcript, max_context_tokens, tokenizer)
    else:
        transcript = tail_text(transcript, int(audio_context.get("max_context_chars", 1500)))
    start_t = audio_context.get("start")
    end_t = audio_context.get("end")
    header = f"Audio transcript for the video segment ({start_t:.2f}s to {end_t:.2f}s):"
    prefix = ""
    if audio_context.get("reused_from_previous_segment") and not audio_context.get("same_timestamp_reuse"):
        ts0 = audio_context.get("turn_segment_start")
        ts1 = audio_context.get("turn_segment_end")
        if ts0 is not None and ts1 is not None:
            prefix = (
                f"This dialogue step has no new video coverage "
                f"({float(ts0):.2f}s–{float(ts1):.2f}s); reusing the last segment's transcript.\n\n"
            )
    return (
        f"{prefix}{header}\n{transcript}\n\n"
        "Use the audio transcript together with the visual memory if it is relevant.\n"
        f"Question: {question}"
    )


def build_short_memory_subtitle_question(
    question: str,
    audio_context: Dict[str, Any],
    mode: str,
    tokenizer: Any = None,
) -> str:
    transcript = str(audio_context.get("text") or "").strip()
    if mode != "prompt" or not transcript:
        return question
    max_context_tokens = int(audio_context.get("max_context_tokens", 0) or 0)
    if tokenizer is not None and max_context_tokens > 0:
        transcript = tail_tokens(transcript, max_context_tokens, tokenizer)
    else:
        transcript = tail_text(transcript, int(audio_context.get("max_context_chars", 1500)))
    start_t = audio_context.get("start")
    end_t = audio_context.get("end")
    header = f"Short-term subtitle context aligned with the current visual memory ({start_t:.2f}s to {end_t:.2f}s):"
    return (
        f"{header}\n{transcript}\n\n"
        "Use these subtitles together with the short-term visual memory if they are relevant.\n"
        f"Question: {question}"
    )


def tail_text(text: str, max_chars: int) -> str:
    text = text.strip()
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return "... " + text[-max_chars:]


def tail_tokens(text: str, max_tokens: int, tokenizer: Any) -> str:
    text = text.strip()
    if max_tokens <= 0:
        return text
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return text
    return "... " + tokenizer.decode(token_ids[-max_tokens:], skip_special_tokens=True).strip()


def save_audio_observation_memory(
    memory_config: Dict[str, Any],
    stream_args: argparse.Namespace,
    audio_context: Dict[str, Any],
    saved_keys: set[str],
) -> bool:
    transcript = str(audio_context.get("text") or "").strip()
    if not transcript or not memory_config.get("user_name"):
        return False
    key = str(audio_context.get("cache_path") or f"{audio_context.get('start')}->{audio_context.get('end')}")
    if key in saved_keys:
        return False
    query = f"[Audio transcript {audio_context.get('start'):.2f}s-{audio_context.get('end'):.2f}s]"
    transcript = tail_text(transcript, int(audio_context.get("memory_max_chars", 1800)))
    memory_config["memory"] = save_local_memory(
        memory_config["memory"],
        [[query, transcript]],
        memory_config["user_name"],
        stream_args,
    )
    saved_keys.add(key)
    refresh_memory_config(memory_config, stream_args)
    return True


AUDIO_MEMORY_HEADER = "Audio transcript aligned with this memory node:"


def strip_audio_memory_section(text: str) -> str:
    return str(text or "").split(f"\n\n{AUDIO_MEMORY_HEADER}", 1)[0].strip()


def iter_tree_nodes(tree: Any) -> Iterable[Any]:
    roots = tree if isinstance(tree, list) else [tree]
    for root in roots:
        if root is None:
            continue
        stack = [root]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(getattr(node, "children", []) or []))


def segment_audio_text(audio_context: Dict[str, Any], start_t: float, end_t: float) -> str:
    texts: List[str] = []
    for segment in audio_context.get("segments", []) or []:
        if not isinstance(segment, dict):
            continue
        seg_start = coerce_time(segment.get("start"))
        seg_end = coerce_time(segment.get("end"))
        text = str(segment.get("text") or "").strip()
        if seg_start is None or seg_end is None or not text:
            continue
        if seg_end <= start_t or seg_start >= end_t:
            continue
        texts.append(text)
    if texts:
        return " ".join(texts).strip()

    context_start = coerce_time(audio_context.get("start"))
    context_end = coerce_time(audio_context.get("end"))
    if context_start is not None and context_end is not None and start_t <= context_start and end_t >= context_end:
        return str(audio_context.get("text") or "").strip()
    return ""


def build_chunk_audio_snippets(
    audio_context: Dict[str, Any],
    segment_start: float,
    segment_end: float,
    num_features: int,
    chunk_size: int,
    max_chars: int,
) -> List[str]:
    if num_features <= 0 or chunk_size <= 0 or segment_end <= segment_start:
        return []

    num_chunks = math.ceil(num_features / chunk_size)
    duration = segment_end - segment_start
    snippets: List[str] = []
    for chunk_idx in range(num_chunks):
        chunk_start = segment_start + duration * chunk_idx / num_chunks
        chunk_end = segment_start + duration * (chunk_idx + 1) / num_chunks
        text = segment_audio_text(audio_context, chunk_start, chunk_end)
        if text:
            text = tail_text(text, max_chars)
            snippets.append(f"[{chunk_start:.2f}s-{chunk_end:.2f}s] {text}")
        else:
            snippets.append("")
    return snippets


def build_asr_segment_memory_units(
    audio_context: Dict[str, Any],
    segment_start: float,
    segment_end: float,
    feature_bank: List[Any],
    max_chars: int,
    num_time_chunks: int = 5,
) -> Tuple[List[List[Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build leaf memory units: equal-duration time bins with ASR text per bin."""
    num_features = len(feature_bank)
    if num_features <= 0 or segment_end <= segment_start or num_time_chunks <= 0:
        return [], [], []

    duration = segment_end - segment_start
    feature_times = [
        segment_start + duration * feature_idx / max(num_features, 1)
        for feature_idx in range(num_features)
    ]

    def count_overlapping_asr_segments(window_start: float, window_end: float) -> int:
        n = 0
        for segment in audio_context.get("segments", []) or []:
            if not isinstance(segment, dict):
                continue
            seg_start = coerce_time(segment.get("start"))
            seg_end = coerce_time(segment.get("end"))
            text = str(segment.get("text") or "").strip()
            if seg_start is None or seg_end is None or not text:
                continue
            if seg_end <= window_start or seg_start >= window_end:
                continue
            n += 1
        return n

    leaf_feature_chunks: List[List[Any]] = []
    audio_texts: List[Dict[str, Any]] = []
    metadata: List[Dict[str, Any]] = []

    for chunk_idx in range(num_time_chunks):
        chunk_start = segment_start + duration * chunk_idx / num_time_chunks
        chunk_end = segment_start + duration * (chunk_idx + 1) / num_time_chunks
        if chunk_idx == num_time_chunks - 1:
            indices = [
                idx
                for idx, feature_time in enumerate(feature_times)
                if chunk_start <= feature_time <= chunk_end
            ]
        else:
            indices = [
                idx
                for idx, feature_time in enumerate(feature_times)
                if chunk_start <= feature_time < chunk_end
            ]
        if not indices:
            midpoint = (chunk_start + chunk_end) / 2
            nearest_idx = min(
                range(num_features),
                key=lambda idx: abs(feature_times[idx] - midpoint),
            )
            indices = [nearest_idx]
        indices = sorted(set(indices))

        overlapping_segments: List[Dict[str, Any]] = []
        for segment in audio_context.get("segments", []) or []:
            if not isinstance(segment, dict):
                continue
            seg_start = coerce_time(segment.get("start"))
            seg_end = coerce_time(segment.get("end"))
            text = str(segment.get("text") or "").strip()
            if seg_start is None or seg_end is None or not text:
                continue
            if seg_end <= chunk_start or seg_start >= chunk_end:
                continue
            overlapping_segments.append({"start": seg_start, "end": seg_end, "text": text})

        raw_text = segment_audio_text(audio_context, chunk_start, chunk_end)
        if raw_text:
            audio_text = tail_text(
                f"[{chunk_start:.2f}s-{chunk_end:.2f}s] {raw_text}",
                max_chars,
            ).strip()
        else:
            audio_text = ""

        leaf_feature_chunks.append([feature_bank[idx] for idx in indices])
        audio_texts.append(
            {
                "text": audio_text,
                "start": chunk_start,
                "end": chunk_end,
                "feature_indices": indices,
                "feature_times": [feature_times[idx] for idx in indices],
                "segments": overlapping_segments,
                "max_chars": max_chars,
            }
        )
        metadata.append(
            {
                "chunk_index": chunk_idx,
                "feature_indices": indices,
                "start": chunk_start,
                "end": chunk_end,
                "num_asr_segments": count_overlapping_asr_segments(chunk_start, chunk_end),
                "chars": len(audio_text),
                "preview": audio_text[:160],
            }
        )

    return leaf_feature_chunks, audio_texts, metadata


class AsrTextMemoryNode:
    """Long-memory tree node for ASR-only StreamChat ablations.

    The original StreamChat long-memory tree stores multimodal centroids plus a
    text caption.  ASR-only has no visual centroids, so this node stores text
    embeddings as centroids and keeps the same depth/children/text abstraction.
    """

    def __init__(
        self,
        centroids: torch.Tensor,
        text: str,
        *,
        start: Optional[float] = None,
        end: Optional[float] = None,
        children: Optional[List[Any]] = None,
        depth: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.centroids = centroids
        self.text = text
        self.start = start
        self.end = end
        self.children = children or []
        self.depth = depth
        self.metadata = metadata or {}


def count_nodes_by_depth_local(nodes: Any) -> Dict[int, int]:
    counts: Dict[int, int] = {}
    for node in iter_tree_nodes(nodes):
        depth = int(getattr(node, "depth", 0) or 0)
        counts[depth] = counts.get(depth, 0) + 1
    return counts


def count_frontier_nodes_by_depth(nodes: Any) -> Dict[int, int]:
    roots = nodes if isinstance(nodes, list) else [nodes]
    counts: Dict[int, int] = {}
    for node in roots:
        if node is None:
            continue
        depth = int(getattr(node, "depth", 0) or 0)
        counts[depth] = counts.get(depth, 0) + 1
    return counts


def encode_asr_text_memory(
    text: str,
    embedding_model: Any,
    embedding_tokenizer: Any,
) -> Optional[torch.Tensor]:
    text = str(text or "").strip()
    if not text or embedding_model is None or embedding_tokenizer is None:
        return None
    try:
        device = next(embedding_model.parameters()).device
    except StopIteration:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = embedding_tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = embedding_model(**inputs)
        hidden = outputs.last_hidden_state
        mask = inputs.get("attention_mask")
        if mask is None:
            pooled = hidden[:, 0]
        else:
            mask_f = mask.unsqueeze(-1).to(dtype=hidden.dtype)
            pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        pooled = F.normalize(pooled, p=2, dim=-1)
    return pooled.detach().cpu()


def build_asr_text_memory_chunks(
    audio_context: Dict[str, Any],
    segment_start: float,
    segment_end: float,
    num_time_chunks: int,
    max_chars: int,
) -> List[Dict[str, Any]]:
    """Build equal-time ASR chunks for the ASR-only long-memory tree."""
    if segment_end <= segment_start or num_time_chunks <= 0:
        return []
    duration = segment_end - segment_start
    chunks: List[Dict[str, Any]] = []
    for chunk_idx in range(int(num_time_chunks)):
        chunk_start = segment_start + duration * chunk_idx / num_time_chunks
        chunk_end = segment_start + duration * (chunk_idx + 1) / num_time_chunks
        raw_text = segment_audio_text(audio_context, chunk_start, chunk_end)
        if not raw_text:
            continue
        text = tail_text(f"[{chunk_start:.2f}s-{chunk_end:.2f}s] {raw_text}", max_chars).strip()
        overlapping_segments: List[Dict[str, Any]] = []
        for segment in audio_context.get("segments", []) or []:
            if not isinstance(segment, dict):
                continue
            seg_start = coerce_time(segment.get("start"))
            seg_end = coerce_time(segment.get("end"))
            seg_text = str(segment.get("text") or "").strip()
            if seg_start is None or seg_end is None or not seg_text:
                continue
            if seg_end <= chunk_start or seg_start >= chunk_end:
                continue
            overlapping_segments.append({"start": seg_start, "end": seg_end, "text": seg_text})
        chunks.append(
            {
                "chunk_index": chunk_idx,
                "start": chunk_start,
                "end": chunk_end,
                "text": text,
                "segments": overlapping_segments,
                "chars": len(text),
                "preview": text[:160],
            }
        )
    return chunks


def summarize_asr_text_nodes(nodes: List[AsrTextMemoryNode], max_chars: int) -> str:
    lines: List[str] = []
    for idx, node in enumerate(nodes, start=1):
        text = str(getattr(node, "text", "") or "").strip()
        if text:
            lines.append(f"ASR memory clip {idx}: {text}")
    summary = " ".join(lines).strip()
    if not summary:
        summary = "ASR memory summary with no transcript text."
    return tail_text(summary, max_chars)


def group_asr_text_tree_once(
    roots: List[AsrTextMemoryNode],
    interval: int,
    num_clusters: int,
    max_chars: int,
) -> Tuple[List[AsrTextMemoryNode], Dict[str, Any]]:
    """Apply one StreamChat-style interval grouping step to text-memory roots."""
    interval = max(1, int(interval))
    depth_counts = count_frontier_nodes_by_depth(roots)
    summarize_depth = 0
    if depth_counts:
        max_depth = max(depth_counts)
        for depth in range(max_depth, -1, -1):
            if depth_counts.get(depth, 0) % interval == 0 and depth_counts.get(depth, 0) > 0:
                summarize_depth = depth
                break
    same_depth = [node for node in roots if int(getattr(node, "depth", 0) or 0) == summarize_depth]
    if len(same_depth) < interval:
        return roots, {
            "grouped": False,
            "summarize_depth": summarize_depth,
            "depth_counts": depth_counts,
            "reason": "not_enough_nodes_at_depth",
        }

    start_index = next(
        (idx for idx, node in enumerate(roots) if int(getattr(node, "depth", 0) or 0) == summarize_depth),
        None,
    )
    if start_index is None:
        return roots, {
            "grouped": False,
            "summarize_depth": summarize_depth,
            "depth_counts": depth_counts,
            "reason": "no_start_index",
        }
    chunk = roots[start_index : start_index + interval]
    if len(chunk) < interval or any(int(getattr(node, "depth", 0) or 0) != summarize_depth for node in chunk):
        return roots, {
            "grouped": False,
            "summarize_depth": summarize_depth,
            "depth_counts": depth_counts,
            "reason": "non_contiguous_depth_chunk",
        }

    child_centroids = [
        getattr(node, "centroids", None)
        for node in chunk
        if getattr(node, "centroids", None) is not None
    ]
    if child_centroids:
        combined = torch.cat([centroid.reshape(-1, centroid.shape[-1]) for centroid in child_centroids], dim=0)
        if combined.shape[0] > max(1, int(num_clusters)):
            parent_centroid = combined.mean(dim=0, keepdim=True)
        else:
            parent_centroid = combined
        parent_centroid = F.normalize(parent_centroid, p=2, dim=-1)
    else:
        parent_centroid = torch.empty(0, 0)
    parent = AsrTextMemoryNode(
        parent_centroid,
        summarize_asr_text_nodes(chunk, max_chars),
        start=min((node.start for node in chunk if node.start is not None), default=None),
        end=max((node.end for node in chunk if node.end is not None), default=None),
        children=list(chunk),
        depth=summarize_depth + 1,
        metadata={
            "source": "asr_text_tree_summary",
            "num_children": len(chunk),
            "child_depth": summarize_depth,
        },
    )
    roots[start_index : start_index + interval] = [parent]
    return roots, {
        "grouped": True,
        "summarize_depth": summarize_depth,
        "depth_counts_before": depth_counts,
        "depth_counts_after": count_frontier_nodes_by_depth(roots),
        "start_index": start_index,
        "num_grouped": len(chunk),
    }


def update_asr_text_memory_tree(
    existing_tree: Optional[List[AsrTextMemoryNode]],
    audio_context: Dict[str, Any],
    segment_start: float,
    segment_end: float,
    args: argparse.Namespace,
    embedding_model: Any,
    embedding_tokenizer: Any,
) -> Tuple[List[AsrTextMemoryNode], Dict[str, Any]]:
    roots: List[AsrTextMemoryNode] = list(existing_tree or [])
    chunks = build_asr_text_memory_chunks(
        audio_context,
        segment_start,
        segment_end,
        int(args.memory_leaf_time_chunks),
        int(args.audio_long_memory_max_chars),
    )
    new_nodes: List[AsrTextMemoryNode] = []
    for chunk in chunks:
        embedding = encode_asr_text_memory(chunk["text"], embedding_model, embedding_tokenizer)
        if embedding is None:
            continue
        new_nodes.append(
            AsrTextMemoryNode(
                embedding,
                chunk["text"],
                start=chunk.get("start"),
                end=chunk.get("end"),
                depth=0,
                metadata={
                    "source": "asr_text_tree_leaf",
                    "chunk_index": chunk.get("chunk_index"),
                    "chars": chunk.get("chars"),
                    "preview": chunk.get("preview"),
                },
            )
        )
    roots.extend(new_nodes)
    roots, group_debug = group_asr_text_tree_once(
        roots,
        int(args.interval),
        int(args.num_clusters),
        int(args.audio_long_memory_max_chars),
    )
    debug = {
        "enabled": True,
        "tree_type": "asr_text_long_memory",
        "segment_start": segment_start,
        "segment_end": segment_end,
        "num_time_chunks": int(args.memory_leaf_time_chunks),
        "new_chunk_count": len(chunks),
        "new_node_count": len(new_nodes),
        "new_chunks": chunks,
        "group_debug": group_debug,
        "tree_root_count": len(roots),
        "tree_depth_counts": count_nodes_by_depth_local(roots),
    }
    print(
        "[ASR-only][text_tree_update] "
        f"segment={segment_start:.2f}->{segment_end:.2f}s "
        f"chunks={len(chunks)} nodes={len(new_nodes)} roots={len(roots)} "
        f"depths={debug['tree_depth_counts']}"
    )
    if chunks:
        print(f"[ASR-only][text_tree_update] preview: {chunks[0]['preview']}")
    return roots, debug


def asr_text_node_similarity(query_embedding: torch.Tensor, node: AsrTextMemoryNode) -> float:
    centroids = getattr(node, "centroids", None)
    if centroids is None or not hasattr(centroids, "numel") or centroids.numel() == 0:
        return float("-inf")
    q = query_embedding.reshape(1, -1)
    c = centroids.reshape(-1, centroids.shape[-1])
    if c.shape[-1] != q.shape[-1]:
        return float("-inf")
    sims = torch.matmul(F.normalize(c, p=2, dim=-1), F.normalize(q, p=2, dim=-1).T).reshape(-1)
    return float(sims.max().item()) if sims.numel() else float("-inf")


def retrieve_asr_text_memory(
    tree: Optional[List[AsrTextMemoryNode]],
    question: str,
    embedding_model: Any,
    embedding_tokenizer: Any,
    top_k: int = 1,
) -> Tuple[List[str], Dict[str, Any]]:
    roots = list(tree or [])
    if not roots:
        return [], {"enabled": True, "tree_type": "asr_text_long_memory", "skipped": "empty_tree"}
    query_embedding = encode_asr_text_memory(question, embedding_model, embedding_tokenizer)
    if query_embedding is None:
        return [], {"enabled": True, "tree_type": "asr_text_long_memory", "skipped": "empty_query_embedding"}

    path_texts: List[str] = []
    path_nodes: List[Dict[str, Any]] = []
    current = max(roots, key=lambda node: asr_text_node_similarity(query_embedding, node))
    while current is not None:
        score = asr_text_node_similarity(query_embedding, current)
        text = str(getattr(current, "text", "") or "").strip()
        if text:
            path_texts.append(text)
            path_nodes.append(
                {
                    "depth": int(getattr(current, "depth", 0) or 0),
                    "start": getattr(current, "start", None),
                    "end": getattr(current, "end", None),
                    "score": score,
                    "preview": text[:160],
                    "num_children": len(getattr(current, "children", []) or []),
                }
            )
        children = list(getattr(current, "children", []) or [])
        current = max(children, key=lambda node: asr_text_node_similarity(query_embedding, node)) if children else None

    keep = max(1, int(top_k))
    selected_texts = path_texts[-keep:]
    selected_nodes = path_nodes[-keep:]

    if not selected_texts:
        flattened = [
            node for node in iter_tree_nodes(roots)
            if str(getattr(node, "text", "") or "").strip()
        ]
        scored = sorted(
            ((asr_text_node_similarity(query_embedding, node), node) for node in flattened),
            key=lambda item: item[0],
            reverse=True,
        )
        for score, node in scored[:keep]:
            text = str(getattr(node, "text", "") or "").strip()
            selected_texts.append(text)
            selected_nodes.append(
                {
                    "depth": int(getattr(node, "depth", 0) or 0),
                    "start": getattr(node, "start", None),
                    "end": getattr(node, "end", None),
                    "score": score,
                    "preview": text[:160],
                    "num_children": len(getattr(node, "children", []) or []),
                }
            )

    debug = {
        "enabled": True,
        "tree_type": "asr_text_long_memory",
        "skipped": None,
        "top_k": int(top_k),
        "selected_count": len(selected_texts),
        "selected_nodes": selected_nodes,
        "selected_path": path_nodes,
        "tree_root_count": len(roots),
        "tree_depth_counts": count_nodes_by_depth_local(roots),
    }
    return selected_texts, debug


def token_count_text(text: str, tokenizer: Any) -> Optional[int]:
    if tokenizer is None:
        return None
    try:
        return len(tokenizer.encode(str(text or ""), add_special_tokens=False))
    except Exception:
        try:
            encoded = tokenizer(str(text or ""))
            ids = getattr(encoded, "input_ids", None)
            if ids is None and isinstance(encoded, dict):
                ids = encoded.get("input_ids")
            return len(ids) if ids is not None else None
        except Exception:
            return None


def build_asr_text_memory_prompt(
    question: str,
    audio_context: Dict[str, Any],
    retrieved_texts: List[str],
    managed_dialogue_context: str,
    args: argparse.Namespace,
    tokenizer: Any,
    dialogue_context_source: str = "direct_dialogue_history_ctxmgr",
) -> Tuple[str, Dict[str, Any]]:
    current_transcript = str(audio_context.get("text") or "").strip()
    max_current_tokens = int(getattr(args, "audio_max_context_tokens", 0) or 0)
    if current_transcript:
        if tokenizer is not None and max_current_tokens > 0:
            current_transcript = tail_tokens(current_transcript, max_current_tokens, tokenizer)
        else:
            current_transcript = tail_text(current_transcript, int(getattr(args, "audio_max_context_chars", 1500)))

    target_total = int(os.environ.get("STREAMCHAT_FAIR_CONTEXT_TARGET_TOKENS", "0") or "0")
    if target_total <= 0:
        target_total = int(getattr(args, "qwen_fair_context_target_tokens", 0) or 0)

    retrieved_block = "\n".join(
        f"- {text.strip()}" for text in retrieved_texts if str(text or "").strip()
    )
    if getattr(args, "audio_context_mode", "both") not in {"memory", "both"}:
        retrieved_block = ""
    if getattr(args, "audio_context_mode", "both") not in {"prompt", "both"}:
        current_transcript = ""
    managed_dialogue_context = str(managed_dialogue_context or "").strip()

    def make_body(memory_text: str, transcript_text: str) -> str:
        parts: List[str] = []
        if managed_dialogue_context:
            context_header = (
                "Low-priority prior dialogue hint from unmanaged raw QA history:"
                if dialogue_context_source == "direct_dialogue_history_raw"
                else "Low-priority prior dialogue hint selected by the dialogue context manager:"
            )
            parts.append(
                f"{context_header}\n"
                f"{managed_dialogue_context}"
            )
        if memory_text:
            parts.append(
                "Relevant long-term ASR memory selected from the streaming text memory tree:\n"
                f"{memory_text}"
            )
        if transcript_text:
            start_t = audio_context.get("start")
            end_t = audio_context.get("end")
            span = (
                f"{float(start_t):.2f}s to {float(end_t):.2f}s"
                if isinstance(start_t, (int, float)) and isinstance(end_t, (int, float))
                else "current segment"
            )
            parts.append(
                f"Current segment ASR transcript ({span}):\n"
                f"{transcript_text}"
            )
        parts.append(
            "Answer the current question using the ASR long memory, current transcript, "
            "and prior dialogue hint only when relevant. If the transcript does not contain "
            "enough evidence, answer with the best supported information from the available context.\n"
            f"Question: {question}"
        )
        return "\n\n".join(parts)

    conv = streamchat.conv_templates[args.conv_mode].copy()

    def render(memory_text: str, transcript_text: str) -> str:
        prompt_body = make_body(memory_text, transcript_text)
        local_conv = streamchat.conv_templates[args.conv_mode].copy()
        local_conv.append_message(local_conv.roles[0], prompt_body)
        local_conv.append_message(local_conv.roles[1], None)
        return local_conv.get_prompt()

    budget_debug: Dict[str, Any] = {
        "fair_context_target_tokens": target_total,
        "current_transcript_tokens_cap": max_current_tokens,
        "retrieved_memory_count_before_budget": len(retrieved_texts),
    }

    prompt = render(retrieved_block, current_transcript)
    if tokenizer is not None and target_total > 0:
        prompt_tokens = token_count_text(prompt, tokenizer)
        if prompt_tokens is not None and prompt_tokens > target_total:
            # First trim retrieved long-memory text; keep the current transcript cap stable.
            no_memory_prompt = render("", current_transcript)
            no_memory_tokens = token_count_text(no_memory_prompt, tokenizer) or 0
            memory_budget = max(0, target_total - no_memory_tokens)
            if memory_budget > 0 and retrieved_block:
                retrieved_block = tail_tokens(retrieved_block, memory_budget, tokenizer)
            else:
                retrieved_block = ""
            prompt = render(retrieved_block, current_transcript)
            prompt_tokens = token_count_text(prompt, tokenizer)
        if prompt_tokens is not None and prompt_tokens > target_total and current_transcript:
            # If dialogue context + current ASR still exceeds the budget, trim current ASR last.
            no_transcript_prompt = render(retrieved_block, "")
            no_transcript_tokens = token_count_text(no_transcript_prompt, tokenizer) or 0
            transcript_budget = max(0, target_total - no_transcript_tokens)
            current_transcript = (
                tail_tokens(current_transcript, transcript_budget, tokenizer)
                if transcript_budget > 0
                else ""
            )
            prompt = render(retrieved_block, current_transcript)

    final_tokens = token_count_text(prompt, tokenizer)
    retrieved_tokens = token_count_text(retrieved_block, tokenizer)
    current_tokens = token_count_text(current_transcript, tokenizer)
    budget_debug.update(
        {
            "prompt_text_tokens": final_tokens,
            "retrieved_memory_tokens": retrieved_tokens,
            "current_transcript_tokens": current_tokens,
            "managed_dialogue_context_chars": len(managed_dialogue_context),
            "retrieved_memory_chars": len(retrieved_block),
            "current_transcript_chars": len(current_transcript),
        }
    )
    return prompt, budget_debug


def inference_with_asr_text_memory(
    asr_text_memory_tree: Optional[List[AsrTextMemoryNode]],
    model: Any,
    tokenizer: Any,
    embedding_model: Any,
    embedding_tokenizer: Any,
    args: argparse.Namespace,
    paths: Dict[str, Path],
    question: str,
    audio_context: Dict[str, Any],
    direct_context_text: str,
    context_debug: Dict[str, Any],
    reference: str,
    qa_class: str,
    end_t: float,
    backend_adapter: ModelBackendAdapter,
    answer_timing: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any]]:
    with paths["streamchat_turn_file"].open("r", encoding="utf-8") as file:
        existing_data = json.load(file)

    retrieved_texts, retrieval_debug = retrieve_asr_text_memory(
        asr_text_memory_tree,
        question,
        embedding_model,
        embedding_tokenizer,
        top_k=max(1, int(getattr(args, "memory_search_top_k", 1) or 1)),
    )
    prompt, budget_debug = build_asr_text_memory_prompt(
        question,
        audio_context,
        retrieved_texts,
        direct_context_text,
        args,
        tokenizer,
        str(context_debug.get("context_source") or "direct_dialogue_history_ctxmgr"),
    )
    retrieval_debug["context_manager"] = context_debug
    retrieval_debug["budget_debug"] = budget_debug
    answer_timing = answer_timing if answer_timing is not None else {}
    answer_timing["used_inputs_embeds"] = False
    answer_timing["memory_token_count"] = 0.0
    if budget_debug.get("prompt_text_tokens") is not None:
        answer_timing["text_token_count"] = float(budget_debug["prompt_text_tokens"])
        answer_timing["total_context_tokens"] = float(budget_debug["prompt_text_tokens"])
    if budget_debug.get("fair_context_target_tokens"):
        answer_timing["fair_context_target_tokens"] = float(budget_debug["fair_context_target_tokens"])
    answer_timing["asr_text_memory_retrieved_tokens"] = float(budget_debug.get("retrieved_memory_tokens") or 0)
    answer_timing["asr_text_current_transcript_tokens"] = float(budget_debug.get("current_transcript_tokens") or 0)
    print(
        "[ASR-only][text_tree_inference] "
        f"retrieved={len(retrieved_texts)} prompt_tokens={budget_debug.get('prompt_text_tokens')} "
        f"target={budget_debug.get('fair_context_target_tokens')}"
    )
    with torch.no_grad():
        raw_output = backend_adapter.generate_answer(
            prompt,
            model,
            tokenizer,
            None,
            temperature=args.temperature,
            top_p=args.top_p,
            num_beams=args.num_beams,
            max_new_tokens=int(getattr(args, "baseline_max_new_tokens", 512) or 512),
            generation_timing=answer_timing,
        )

    output = clean_answer_generation(raw_output)
    print("StreamChat-ASR-only:", output)
    existing_data.append(
        {
            "time": end_t,
            "question": question,
            "retrieval_question": question,
            "text_memory_retrieval": retrieval_debug,
            "label": reference,
            "predict": output,
            "raw_predict": raw_output if raw_output != output else None,
            "class": qa_class,
            "process_time": None,
            "ablation": "asr_only_text_tree",
        }
    )
    write_json(paths["streamchat_turn_file"], existing_data)
    torch.cuda.empty_cache()
    return output, retrieval_debug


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
            if not getattr(resolve_audio_source_for_clip, "_reported", None):
                resolve_audio_source_for_clip._reported = set()
            reported = resolve_audio_source_for_clip._reported
            key = (str(video_path), str(candidate))
            if key not in reported:
                print(f"[Omni][audio_memory] using fallback audio {candidate} for {video_path}")
                reported.add(key)
            return candidate

    return video_path


def extract_audio_clip_for_memory(
    video_path: Path,
    start_t: float,
    end_t: float,
    args: argparse.Namespace,
    paths: Dict[str, Path],
    cache_tag: str,
) -> Optional[Path]:
    if end_t <= start_t:
        return None

    cache_dir = get_audio_cache_dir(args, paths)
    raw = f"{video_path.resolve()}|{start_t:.3f}|{end_t:.3f}|{cache_tag}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    audio_path = cache_dir / "clips" / f"{video_path.stem}_{start_t:.2f}_{end_t:.2f}_{cache_tag}_{digest}.wav"
    if audio_path.exists():
        return audio_path

    source_path = resolve_audio_source_for_clip(video_path)
    ffmpeg_cmd = [
        get_ffmpeg_binary(),
        "-y",
        "-nostdin",
        "-loglevel",
        "error",
        "-ss",
        f"{start_t:.3f}",
        "-to",
        f"{end_t:.3f}",
        "-i",
        str(source_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(audio_path),
    ]
    extracted = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, check=False)
    if extracted.returncode != 0:
        print(
            "[Omni][audio_memory] audio extraction failed "
            f"{start_t:.2f}->{end_t:.2f}s from {source_path}: {extracted.stderr.strip()}"
        )
        return None
    return audio_path


def sample_frames_for_omni_description(
    video_path: Path,
    start_t: float,
    end_t: float,
    paths: Dict[str, Path],
    tag: str,
    max_frames: int = 4,
) -> List[Path]:
    frame_dir = paths["audio_cache_dir"] / "omni_desc_frames" / tag
    frame_dir.mkdir(parents=True, exist_ok=True)
    timestamps = sample_times_for_omni_description(start_t, end_t, max_frames)
    cap = cv2.VideoCapture(str(video_path))
    saved: List[Path] = []
    try:
        for idx, timestamp in enumerate(timestamps):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            frame_path = frame_dir / f"frame_{idx:02d}_{timestamp:.2f}.jpg"
            cv2.imwrite(str(frame_path), frame)
            saved.append(frame_path)
    finally:
        cap.release()
    return saved


def sample_times_for_omni_description(
    start_t: float,
    end_t: float,
    max_items: int,
) -> List[float]:
    duration = max(0.0, end_t - start_t)
    if duration <= 0:
        return []
    count = max(1, int(max_items))
    return [start_t + duration * (idx + 0.5) / count for idx in range(count)]


def extract_audio_clips_for_omni_description(
    video_path: Path,
    timestamps: List[float],
    segment_start: float,
    segment_end: float,
    args: argparse.Namespace,
    paths: Dict[str, Path],
    cache_tag: str,
) -> List[Path]:
    if not timestamps:
        return []
    max_clips = max(0, int(os.environ.get("STREAMCHAT_QWEN_OMNI_DESC_AUDIO_CLIPS", "2")))
    clip_seconds = max(0.0, float(os.environ.get("STREAMCHAT_QWEN_OMNI_DESC_AUDIO_SECONDS", "8")))
    if max_clips <= 0 or clip_seconds <= 0:
        return []

    audio_paths: List[Path] = []
    half = clip_seconds / 2.0
    for idx, timestamp in enumerate(timestamps[:max_clips]):
        clip_start = max(segment_start, timestamp - half)
        clip_end = min(segment_end, timestamp + half)
        audio_path = extract_audio_clip_for_memory(
            video_path,
            clip_start,
            clip_end,
            args,
            paths,
            f"{cache_tag}_desc{idx}",
        )
        if audio_path is not None:
            audio_paths.append(audio_path)
    return audio_paths


def visual_feature_interval(
    segment_start: float,
    segment_end: float,
    num_features: int,
    feature_idx: int,
) -> Tuple[float, float]:
    duration = max(0.0, segment_end - segment_start)
    if duration <= 0 or num_features <= 0:
        return segment_start, segment_start
    start = segment_start + duration * feature_idx / num_features
    end = segment_start + duration * (feature_idx + 1) / num_features
    return start, end


def compress_audio_feature_span(audio_feature: torch.Tensor, max_tokens: int) -> torch.Tensor:
    if audio_feature.ndim != 2 or audio_feature.shape[0] == 0:
        return audio_feature
    max_tokens = int(max_tokens)
    if max_tokens <= 0:
        return audio_feature
    if max_tokens == 1:
        return audio_feature.mean(dim=0, keepdim=True)
    if audio_feature.shape[0] <= max_tokens:
        return audio_feature
    chunks = torch.chunk(audio_feature, max_tokens, dim=0)
    return torch.stack([chunk.mean(dim=0) for chunk in chunks if chunk.numel() > 0], dim=0)


def sample_audio_features_for_visual_intervals(
    audio_feature: torch.Tensor,
    segment_start: float,
    segment_end: float,
    num_features: int,
    selected_indices: List[int],
    chunk_start: float,
    chunk_end: float,
    tokens_per_visual_frame: int,
) -> torch.Tensor:
    """Compress audio spans that match the temporal bin represented by each visual frame."""
    if audio_feature.ndim != 2 or audio_feature.shape[0] == 0:
        return audio_feature
    tokens_per_visual_frame = int(tokens_per_visual_frame)
    duration = max(1e-6, chunk_end - chunk_start)
    picked: List[torch.Tensor] = []
    num_audio_tokens = audio_feature.shape[0]
    for feature_idx in selected_indices:
        bin_start, bin_end = visual_feature_interval(
            segment_start,
            segment_end,
            num_features,
            feature_idx,
        )
        bin_start = max(chunk_start, bin_start)
        bin_end = min(chunk_end, bin_end)
        if bin_end <= bin_start:
            continue
        rel_start = max(0.0, min(1.0, (bin_start - chunk_start) / duration))
        rel_end = max(0.0, min(1.0, (bin_end - chunk_start) / duration))
        token_start = max(0, min(num_audio_tokens - 1, int(math.floor(rel_start * num_audio_tokens))))
        token_end = max(token_start + 1, min(num_audio_tokens, int(math.ceil(rel_end * num_audio_tokens))))
        picked.append(compress_audio_feature_span(audio_feature[token_start:token_end], tokens_per_visual_frame))
    return torch.cat(picked, dim=0) if picked else audio_feature[:0]


def build_omni_audio_visual_feature_bank(
    video_path: Path,
    segment_start: float,
    segment_end: float,
    feature_bank: List[Any],
    args: argparse.Namespace,
    paths: Dict[str, Path],
    backend_adapter: ModelBackendAdapter,
    model: Any,
    processor: Any,
) -> Tuple[List[Any], List[List[Any]], List[Dict[str, Any]]]:
    """Build original-style leaf chunks whose units contain aligned AV embeddings.

    Each returned leaf chunk contains multiple per-time AV units, so the regular
    long-memory update path can run k-means inside a leaf before creating the
    ``MultimodalTreeNode``. This matches the original StreamChat abstraction:
    leaf node = clustered centroids + a caption/description text.
    """
    num_features = len(feature_bank)
    if num_features <= 0 or segment_end <= segment_start:
        return [], [], []

    num_time_chunks = max(1, int(args.memory_leaf_time_chunks))
    duration = segment_end - segment_start
    feature_times = [
        segment_start + duration * (feature_idx + 0.5) / max(num_features, 1)
        for feature_idx in range(num_features)
    ]
    audio_tokens_per_visual_frame = int(
        os.environ.get("STREAMCHAT_QWEN_OMNI_AUDIO_TOKENS_PER_VISUAL_FRAME", "0")
    )

    unified_feature_bank: List[Any] = []
    leaf_feature_chunks: List[List[Any]] = []
    metadata: List[Dict[str, Any]] = []
    for chunk_idx in range(num_time_chunks):
        chunk_start = segment_start + duration * chunk_idx / num_time_chunks
        chunk_end = segment_start + duration * (chunk_idx + 1) / num_time_chunks
        if chunk_idx == num_time_chunks - 1:
            indices = [
                idx
                for idx, feature_time in enumerate(feature_times)
                if chunk_start <= feature_time <= chunk_end
            ]
        else:
            indices = [
                idx
                for idx, feature_time in enumerate(feature_times)
                if chunk_start <= feature_time < chunk_end
            ]
        if not indices:
            midpoint = (chunk_start + chunk_end) / 2
            nearest_idx = min(
                range(num_features),
                key=lambda idx: abs(feature_times[idx] - midpoint),
            )
            indices = [nearest_idx]
        indices = sorted(set(indices))

        leaf_units: List[Any] = []
        audio_feature_shape: Optional[Tuple[int, ...]] = None

        description = ""
        try:
            desc_tag = hashlib.sha1(
                f"{video_path}:{chunk_start:.3f}:{chunk_end:.3f}".encode("utf-8")
            ).hexdigest()[:12]
            desc_frames = int(os.environ.get("STREAMCHAT_QWEN_OMNI_DESC_FRAMES", "4"))
            desc_timestamps = sample_times_for_omni_description(
                chunk_start,
                chunk_end,
                desc_frames,
            )
            image_paths = sample_frames_for_omni_description(
                video_path,
                chunk_start,
                chunk_end,
                paths,
                desc_tag,
                max_frames=desc_frames,
            )
            description_audio_paths = extract_audio_clips_for_omni_description(
                video_path,
                desc_timestamps,
                chunk_start,
                chunk_end,
                args,
                paths,
                f"qwen3_omni_memory_{desc_tag}",
            )
            if image_paths or description_audio_paths:
                description = backend_adapter.describe_audio_visual_clip(
                    image_paths,
                    description_audio_paths,
                    processor,
                    model,
                    (
                        "Describe the visible scene and the audible content in this video segment "
                        "as one concise memory entry in 1-2 sentences, under 80 words. Mention only "
                        "the most important actions, people, objects, spoken information, and sounds. "
                        "Do not say that you cannot view or hear it."
                    ),
                    max_new_tokens=int(os.environ.get("STREAMCHAT_QWEN_OMNI_DESC_TOKENS", "64")),
                )
        except Exception as exc:
            print(
                "[Omni][audio_memory] native description failed "
                f"{chunk_start:.2f}->{chunk_end:.2f}s: {exc}"
            )

        if not description:
            description = (
                "Integrated audio-visual memory description: "
                f"video segment {chunk_start:.2f}s-{chunk_end:.2f}s."
            )

        for feature_idx in indices:
            visual_feature = flatten_memory_feature(feature_bank[feature_idx].detach().cpu())
            unit_features = [visual_feature]
            modality_spans: List[Dict[str, Any]] = [
                {
                    "modality": "video",
                    "length": streamchat.memory_token_length(visual_feature),
                }
            ]
            unit_audio_shape = None
            unit_start, unit_end = visual_feature_interval(
                segment_start,
                segment_end,
                num_features,
                feature_idx,
            )
            unit_start = max(chunk_start, unit_start)
            unit_end = min(chunk_end, unit_end)
            if unit_end > unit_start:
                unit_audio_path = extract_audio_clip_for_memory(
                    video_path,
                    unit_start,
                    unit_end,
                    args,
                    paths,
                    f"qwen3_omni_memory_chunk{chunk_idx}_unit{feature_idx}",
                )
                unit_audio_feature = None
                if unit_audio_path is not None:
                    try:
                        unit_audio_feature = backend_adapter.encode_audio_file(
                            unit_audio_path,
                            processor,
                            model,
                            args.main_device,
                        )
                    except Exception as exc:
                        print(
                            "[Omni][audio_memory] audio unit encoding failed "
                            f"{unit_start:.2f}->{unit_end:.2f}s: {exc}"
                        )
                if unit_audio_feature is not None:
                    unit_audio_feature = unit_audio_feature.detach().cpu()
                    unit_audio_feature = compress_audio_feature_span(
                        unit_audio_feature,
                        audio_tokens_per_visual_frame,
                    )
                    unit_audio_feature = flatten_memory_feature(unit_audio_feature)
                    if unit_audio_feature.numel() > 0:
                        unit_features.append(unit_audio_feature)
                        modality_spans.append(
                            {
                                "modality": "audio",
                                "length": streamchat.memory_token_length(unit_audio_feature),
                            }
                        )
                    unit_audio_shape = tuple(unit_audio_feature.shape)
                    audio_feature_shape = unit_audio_shape

            unified_unit = torch.cat(unit_features, dim=0)
            if unified_unit.ndim == 2:
                unified_unit = unified_unit.unsqueeze(1)
            streamchat.set_memory_modality_spans(unified_unit, modality_spans)
            leaf_units.append(unified_unit)
            unified_feature_bank.append(unified_unit)

        leaf_feature_chunks.append(leaf_units)
        print(
            "[Omni][audio_memory] built aligned AV leaf "
            f"chunk={chunk_idx} units={len(leaf_units)} "
            f"with_audio={sum(1 for unit in leaf_units if len(streamchat.get_memory_modality_spans(unit)) > 1)} "
            f"time={chunk_start:.2f}->{chunk_end:.2f}s"
        )
        metadata.append(
            {
                "chunk_index": chunk_idx,
                "feature_indices": indices,
                "start": chunk_start,
                "end": chunk_end,
                "num_visual_features": len(indices),
                "has_audio_feature": audio_feature_shape is not None,
                "audio_feature_shape": audio_feature_shape,
                "audio_tokens_per_visual_frame": audio_tokens_per_visual_frame,
                "num_av_units": len(leaf_units),
                "modality_spans": streamchat.merge_memory_modality_spans(leaf_units),
                "description": description,
            }
        )

    return unified_feature_bank, leaf_feature_chunks, metadata


def build_omni_short_audio_visual_feature_bank(
    video_path: Path,
    segment_start: float,
    segment_end: float,
    feature_bank: List[Any],
    args: argparse.Namespace,
    paths: Dict[str, Path],
    backend_adapter: ModelBackendAdapter,
    model: Any,
    processor: Any,
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Build recent short-memory units from a visual frame and nearby audio."""
    num_features = len(feature_bank)
    if num_features <= 0 or segment_end <= segment_start:
        return [], []

    short_window = max(1, int(args.short_window))
    start_idx = max(0, num_features - short_window)
    audio_tokens_per_visual_frame = int(
        os.environ.get("STREAMCHAT_QWEN_OMNI_AUDIO_TOKENS_PER_VISUAL_FRAME", "0")
    )

    units: List[Any] = []
    metadata: List[Dict[str, Any]] = []
    for feature_idx in range(start_idx, num_features):
        clip_start, clip_end = visual_feature_interval(
            segment_start,
            segment_end,
            num_features,
            feature_idx,
        )
        timestamp = (clip_start + clip_end) / 2
        visual_feature = flatten_memory_feature(feature_bank[feature_idx].detach().cpu())
        unit_features = [visual_feature]
        modality_spans: List[Dict[str, Any]] = [
            {
                "modality": "video",
                "length": streamchat.memory_token_length(visual_feature),
            }
        ]
        audio_feature_shape: Optional[Tuple[int, ...]] = None

        if clip_end > clip_start:
            audio_path = extract_audio_clip_for_memory(
                video_path,
                clip_start,
                clip_end,
                args,
                paths,
                f"qwen3_omni_short_{feature_idx}",
            )
            if audio_path is not None:
                try:
                    audio_feature = backend_adapter.encode_audio_file(
                        audio_path,
                        processor,
                        model,
                        args.main_device,
                    )
                except Exception as exc:
                    print(
                        "[Omni][short_audio_memory] audio encoding failed "
                        f"{clip_start:.2f}->{clip_end:.2f}s: {exc}"
                    )
                    audio_feature = None
                if audio_feature is not None:
                    audio_feature = audio_feature.detach().cpu()
                    audio_feature = compress_audio_feature_span(
                        audio_feature,
                        audio_tokens_per_visual_frame,
                    )
                    audio_feature = flatten_memory_feature(audio_feature)
                    if audio_feature.numel() > 0:
                        unit_features.append(audio_feature)
                        modality_spans.append(
                            {
                                "modality": "audio",
                                "length": streamchat.memory_token_length(audio_feature),
                            }
                        )
                    audio_feature_shape = tuple(audio_feature.shape)

        unit = torch.cat(unit_features, dim=0)
        if unit.ndim == 2:
            unit = unit.unsqueeze(1)
        streamchat.set_memory_modality_spans(unit, modality_spans)
        units.append(unit)
        metadata.append(
            {
                "feature_index": feature_idx,
                "timestamp": timestamp,
                "start": clip_start,
                "end": clip_end,
                "has_audio_feature": audio_feature_shape is not None,
                "audio_feature_shape": audio_feature_shape,
                "audio_tokens_per_visual_frame": audio_tokens_per_visual_frame,
                "modality_spans": modality_spans,
            }
        )

    return units, metadata


def write_node_audio_text(node: Any, audio_text: str, max_chars: int) -> None:
    base_text = strip_audio_memory_section(getattr(node, "text", ""))
    node._audio_memory_text = tail_text(audio_text, max_chars) if audio_text else ""
    if node._audio_memory_text:
        node.text = f"{base_text}\n\n{AUDIO_MEMORY_HEADER}\n{node._audio_memory_text}"
    else:
        node.text = base_text


def refresh_parent_audio_memory(tree: Any, max_chars: int) -> None:
    def visit(node: Any) -> str:
        children = getattr(node, "children", []) or []
        child_audio = [visit(child) for child in children]
        if children:
            audio_text = "\n".join(text for text in child_audio if text).strip()
            write_node_audio_text(node, audio_text, max_chars)
        return getattr(node, "_audio_memory_text", "")

    roots = tree if isinstance(tree, list) else [tree]
    for root in roots:
        if root is not None:
            visit(root)


def augment_long_memory_tree_with_audio(
    long_memory_tree: Any,
    audio_context: Dict[str, Any],
    segment_start: float,
    segment_end: float,
    num_features: int,
    chunk_size: int,
    max_chars: int,
) -> List[Dict[str, Any]]:
    if long_memory_tree is None or num_features <= 0:
        return []

    chunk_audio_snippets = build_chunk_audio_snippets(
        audio_context,
        segment_start,
        segment_end,
        num_features,
        chunk_size,
        max_chars,
    )
    if not chunk_audio_snippets:
        return []

    new_leaf_nodes = [
        node
        for node in iter_tree_nodes(long_memory_tree)
        if getattr(node, "depth", None) == 0 and not getattr(node, "_audio_memory_augmented", False)
    ]

    augmented_chunks: List[Dict[str, Any]] = []
    for chunk_idx, (node, audio_text) in enumerate(zip(new_leaf_nodes, chunk_audio_snippets)):
        node._audio_memory_augmented = True
        if audio_text:
            write_node_audio_text(node, audio_text, max_chars)
            augmented_chunks.append(
                {
                    "chunk_index": chunk_idx,
                    "chars": len(audio_text),
                    "preview": audio_text[:160],
                }
            )
        else:
            node._audio_memory_text = ""

    refresh_parent_audio_memory(long_memory_tree, max_chars)
    print(
        "[ASR][long_memory_tree] "
        f"leaf_nodes={len(new_leaf_nodes)} chunks={len(chunk_audio_snippets)} "
        f"augmented={len(augmented_chunks)}"
    )
    if augmented_chunks:
        print(f"[ASR][long_memory_tree] preview: {augmented_chunks[0]['preview']}")
    return augmented_chunks


def clean_text_generation(text: str, prompt: str = "") -> str:
    cleaned = str(text or "").strip()
    if prompt and cleaned.startswith(prompt):
        cleaned = cleaned[len(prompt):].strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    if cleaned.startswith("<think>"):
        cleaned = cleaned.replace("<think>", "", 1).strip()
    cleaned = re.sub(r"(?is)</?think\b[^>\n]*>?", "", cleaned).strip()
    if cleaned.lower().startswith("answer:"):
        cleaned = cleaned.split(":", 1)[1].strip()
    return cleaned.strip()


def clean_answer_generation(text: str) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""

    had_unclosed_think = "<think>" in cleaned.lower() and "</think>" not in cleaned.lower()
    cleaned = re.sub(r"(?is)<think>.*?</think>", "", cleaned).strip()
    if "<think>" in cleaned.lower():
        after_think = re.sub(r"(?is)^.*?<think>", "", cleaned, count=1).strip()
        answer_match = re.search(r"(?is)(?:final answer|answer)\s*:\s*(.+)$", after_think)
        cleaned = answer_match.group(1).strip() if answer_match else after_think

    reasoning_markers = (
        "thinking process:",
        "1.  **analyze the request:**",
        "1. **analyze the request:**",
        "**analyze the request:**",
        "analyze the request:",
        "evaluate the provided information:",
        "the user wants",
    )
    lowered = cleaned.lower()
    if had_unclosed_think and any(marker in lowered for marker in reasoning_markers):
        answer_match = re.search(r"(?is)(?:final answer|answer)\s*:\s*(.+)$", cleaned)
        if answer_match:
            cleaned = answer_match.group(1).strip()
            lowered = cleaned.lower()
        else:
            return ""
    if any(marker in lowered for marker in reasoning_markers):
        lines = cleaned.splitlines()
        answer_start = None
        for idx, line in enumerate(lines):
            stripped = line.strip()
            low = stripped.lower()
            if not stripped:
                continue
            if low.startswith(("final answer:", "answer:")):
                answer_start = idx
                break
            if idx > 0 and not re.match(r"^(\d+[\).]|[-*]|\*\*|input:|task:|constraint:|audio transcript:|visual memory:)", stripped, re.I):
                if not any(marker in low for marker in reasoning_markers):
                    answer_start = idx
                    break
        if answer_start is not None:
            cleaned = "\n".join(lines[answer_start:]).strip()
        else:
            cleaned = re.sub(r"(?is)^.*?(?:final answer:|answer:)\s*", "", cleaned).strip()

    cleaned = re.sub(r"(?im)^\s*(final answer|answer)\s*:\s*", "", cleaned).strip()
    cleaned = re.sub(r"(?is)</?think\b[^>\n]*>?", "", cleaned).strip()
    return cleaned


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
    backend_adapter: ModelBackendAdapter,
    model: Any,
    tokenizer: Any,
    dialogue_history_text: str,
    question: str,
    max_new_tokens: int,
    max_chars: int,
) -> Tuple[str, Dict[str, Any]]:
    history_text = str(dialogue_history_text or "").strip()
    if not history_text:
        return "", {
            "enabled": True,
            "skipped": "empty_dialogue_history",
            "dialogue_history_chars": 0,
            "managed_context_chars": 0,
        }
    prompt = (
        "You are a dialogue context manager for multi-turn video question answering.\n"
        "Select only prior dialogue facts that are directly useful for answering the current question. "
        "Do not answer the current question. Do not add new facts. "
        "Do not include reasoning, analysis, formatting instructions, or <think> tags.\n\n"
        f"Dialogue history:\n{history_text}\n\n"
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
    generation_prompt = prompt
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            generation_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            generation_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if "<think>" not in generation_prompt[-64:]:
                generation_prompt += "<think>\n\n</think>\n\n"
        except Exception:
            generation_prompt = (
                "<|im_start|>user\n"
                f"{prompt}<|im_end|>\n"
                "<|im_start|>assistant\n"
                "<think>\n\n</think>\n\n"
            )
    raw = backend_adapter.generate_answer(
        generation_prompt,
        model,
        tokenizer,
        None,
        temperature=0.0,
        top_p=None,
        num_beams=1,
        max_new_tokens=max_new_tokens,
    )
    generated = clean_text_generation(raw, prompt=generation_prompt)
    managed = normalize_managed_dialogue_context(generated, max_chars=max_chars)
    return managed, {
        "enabled": True,
        "skipped": None,
        "dialogue_history_chars": len(history_text),
        "raw_output": generated,
        "managed_context": managed,
        "managed_context_chars": len(managed),
        "max_new_tokens": max_new_tokens,
        "max_chars": max_chars,
    }


def format_direct_dialogue_history(history: List[Dict[str, str]]) -> str:
    if not history:
        return ""
    lines = ["Previous dialogue context:"]
    for idx, item in enumerate(history, start=1):
        q = str(item.get("question") or "").strip()
        a = str(item.get("answer") or "").strip()
        if not q and not a:
            continue
        lines.append(f"Turn {idx} question: {q}")
        lines.append(f"Turn {idx} answer: {a}")
    return "\n".join(lines) if len(lines) > 1 else ""


def prepend_managed_context(question: str, managed_context: str) -> str:
    if not managed_context:
        return question
    return (
        f"{managed_context}\n\n"
        f"Current question: {question}\n"
        "Use the prior dialogue context only if it is relevant; answer from the video and transcript evidence."
    )


def prepend_raw_dialogue_context(question: str, dialogue_history_text: str, max_chars: int) -> str:
    """Inject bounded, un-summarized dialogue history for the no-ctxmgr ablation.

    The raw-history ablation must still expose the prior self-generated QA turns;
    otherwise ``self + manager=none`` silently becomes a single-turn run.  Use
    the same character budget as the selective context manager output so the
    ablation does not receive an unbounded extra prompt.  The current question
    remains outside that auxiliary budget.
    """
    raw_context = cap_dialogue_context_chars(str(dialogue_history_text or ""), max_chars)
    if not raw_context:
        return question
    return (
        "Previous dialogue context (unmanaged raw QA history):\n"
        f"{raw_context}\n\n"
        f"Current question: {question}\n"
        "Use prior dialogue only for reference and continuity; answer from the current video and transcript evidence."
    )


def cap_dialogue_context_chars(text: str, max_chars: int) -> str:
    """Return raw dialogue context whose serialized length is at most max_chars."""
    text = str(text or "").strip()
    max_chars = max(0, int(max_chars))
    if max_chars == 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= 4:
        return text[-max_chars:]
    return "... " + text[-(max_chars - 4):]


def inference_with_separate_retrieval_question(
    long_memory_tree: Any,
    short_memory_buffer: Any,
    frame_rate: int,
    model: Any,
    embedding_model: Any,
    tokenizer: Any,
    embedding_tokenizer: Any,
    frame_line: List[float],
    args: argparse.Namespace,
    memory_config: Dict[str, Any],
    stream_args: argparse.Namespace,
    paths: Dict[str, Path],
    retrieval_question: str,
    generation_question: str,
    reference: str,
    qa_class: str,
    end_t: float,
    backend_adapter: ModelBackendAdapter,
    answer_timing: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any]]:
    with paths["streamchat_turn_file"].open("r", encoding="utf-8") as file:
        existing_data = json.load(file)

    print("time_line", [t * frame_rate for t in frame_line])
    print("<<<< transfer finish and start to inference >>>>")
    with torch.no_grad():
        print("<<<< Retrival Context >>>>")
        searched_history, retrieval_debug = streamchat.build_prompt_with_search_memory_only_related(
            retrieval_question,
            memory_config["user_name"],
            memory_config["user_memory_index"],
            memory_config["local_memory_qa"],
            memory_config["only_related_prompt"],
            memory_config["user_keyword"],
            memory_config["ai_keyword"],
            memory_config["boot_actual_name"],
            return_retrieval_debug=True,
        )
        print("<<<< context retrieval finished  >>>>")
        output, process_time, _ = streamchat.longva_inference_with_embedding_multi_modal(
            generation_question,
            args.num_frames,
            args.conv_mode,
            model,
            embedding_model,
            tokenizer,
            embedding_tokenizer,
            None,
            short_memory_buffer,
            long_memory_tree,
            searched_history,
            backend_adapter=backend_adapter,
            answer_timing=answer_timing,
        )

    raw_output = output
    output = clean_answer_generation(raw_output)
    print("LongVA:", output)
    existing_data.append(
        {
            "time": end_t,
            "question": generation_question,
            "retrieval_question": retrieval_question,
            "text_memory_retrieval": retrieval_debug,
            "label": reference,
            "predict": output,
            "raw_predict": raw_output if raw_output != output else None,
            "class": qa_class,
            "process_time": process_time,
        }
    )
    write_json(paths["streamchat_turn_file"], existing_data)
    torch.cuda.empty_cache()
    return output, retrieval_debug


def inference_with_direct_dialogue_context(
    long_memory_tree: Any,
    short_memory_buffer: Any,
    frame_rate: int,
    model: Any,
    embedding_model: Any,
    tokenizer: Any,
    embedding_tokenizer: Any,
    frame_line: List[float],
    args: argparse.Namespace,
    paths: Dict[str, Path],
    generation_question: str,
    direct_context_text: str,
    context_debug: Dict[str, Any],
    reference: str,
    qa_class: str,
    end_t: float,
    backend_adapter: ModelBackendAdapter,
    answer_timing: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any]]:
    with paths["streamchat_turn_file"].open("r", encoding="utf-8") as file:
        existing_data = json.load(file)

    print("time_line", [t * frame_rate for t in frame_line])
    print("<<<< transfer finish and start to inference >>>>")
    direct_context_text = str(direct_context_text or "").strip()
    searched_history = None
    if direct_context_text:
        searched_history = (
            "Low-priority prior dialogue hint. Use the earlier QA facts below only if they "
            "directly resolve references or continuity in the current question. The current "
            "video frames, audio transcript, visual memory, and current question are primary "
            "evidence and must not be overridden or shortened because of this hint.\n"
            f"{direct_context_text}\n\n"
        )
    context_source = str(context_debug.get("context_source") or "direct_dialogue_history_ctxmgr")
    retrieval_debug = {
        "retrieval_disabled": True,
        "context_source": context_source,
        "context_priority": "low_priority_hint_current_video_audio_primary",
        "context_manager": context_debug,
        "managed_context_chars": int(context_debug.get("managed_context_chars", 0) or 0),
        "dialogue_context_chars": len(direct_context_text),
    }
    with torch.no_grad():
        output, process_time, _ = streamchat.longva_inference_with_embedding_multi_modal(
            generation_question,
            args.num_frames,
            args.conv_mode,
            model,
            embedding_model,
            tokenizer,
            embedding_tokenizer,
            None,
            short_memory_buffer,
            long_memory_tree,
            searched_history,
            backend_adapter=backend_adapter,
            answer_timing=answer_timing,
        )

    raw_output = output
    output = clean_answer_generation(raw_output)
    print("LongVA:", output)
    existing_data.append(
        {
            "time": end_t,
            "question": generation_question,
            "retrieval_question": None,
            "text_memory_retrieval": retrieval_debug,
            "label": reference,
            "predict": output,
            "raw_predict": raw_output if raw_output != output else None,
            "class": qa_class,
            "process_time": process_time,
        }
    )
    write_json(paths["streamchat_turn_file"], existing_data)
    torch.cuda.empty_cache()
    return output, retrieval_debug


def make_streamchat_args(args: argparse.Namespace, paths: Dict[str, Path]) -> argparse.Namespace:
    """Build an argparse namespace with names expected by original functions."""
    ns = argparse.Namespace(**vars(args))
    ns.model_name = args.model_name
    ns.conv_mode = args.conv_mode
    ns.chunk_size = args.chunk_size
    ns.num_clusters = args.num_clusters
    ns.short_window = args.short_window
    ns.remember_window = args.remember_window
    ns.compress_rate = args.compress_rate
    ns.num_beams = args.num_beams
    ns.top_p = args.top_p
    ns.memory_basic_dir = str(paths["memory_dir"])
    ns.memory_file = "memory.json"
    ns.save_file = str(paths["streamchat_turn_file"])
    ns.annotations = str(args.dataset)
    ns.video_dir = str(args.video_root or "")
    ns.num_chunks = 1
    ns.chunk_idx = 0
    ns.device = args.main_device
    ns.model_base = None
    ns.model_backend = args.model_backend
    return ns


def build_memory_config(args: argparse.Namespace, stream_args: argparse.Namespace, memory_path: Path) -> Dict[str, Any]:
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    if not memory_path.exists():
        write_json(memory_path, {})

    model_config.embedding_model_dict["minilm-l6"] = args.memory_embedding_model
    local_doc_qa_module.embedding_model_dict["minilm-l6"] = args.memory_embedding_model
    local_memory_qa = LocalMemoryRetrieval()
    local_memory_qa.init_cfg(
        embedding_model="minilm-l6",
        embedding_device=args.main_device,
        top_k=args.memory_search_top_k,
        language=args.language,
    )

    memory = json.loads(memory_path.read_text(encoding="utf-8"))
    user_name = "User"
    _, user_memory, memory, user_name, user_memory_index = enter_name(
        user_name, memory, local_memory_qa, stream_args
    )
    return {
        "user_memory": user_memory,
        "user_name": user_name,
        "user_memory_index": user_memory_index,
        "local_memory_qa": local_memory_qa,
        "only_related_prompt": only_related_prompt_dict_ego()[args.language],
        "user_keyword": "[|User|]",
        "ai_keyword": "[|AI|]",
        "boot_actual_name": "AI",
        "language": args.language,
        "memory": memory,
    }


def refresh_memory_config(memory_config: Dict[str, Any], stream_args: argparse.Namespace) -> None:
    user_name = memory_config["user_name"]
    memory = memory_config["memory"]
    local_memory_qa = memory_config["local_memory_qa"]
    _, user_memory, memory, user_name, user_memory_index = enter_name(
        user_name, memory, local_memory_qa, stream_args
    )
    memory_config["user_memory"] = user_memory
    memory_config["memory"] = memory
    memory_config["user_name"] = user_name
    memory_config["user_memory_index"] = user_memory_index


def load_models(args: argparse.Namespace):
    disable_torch_init()
    main_device = args.main_device
    model_path = resolve_hf_snapshot(args.model_name, args.cache_dir, args.hf_local_files_only)
    summary_model_path = (
        resolve_hf_snapshot(args.summary_model_path, args.cache_dir, args.hf_local_files_only)
        if str(args.summary_model_path or "").strip()
        else ""
    )
    embedding_model_id = resolve_hf_snapshot(args.embedding_model_id, args.cache_dir, args.hf_local_files_only)
    model_name = get_model_name_from_path(model_path)
    loader_name = args.loader_model_name or model_name
    backend_adapter = get_model_backend(args.model_backend)
    main_device_map = args.main_device_map or main_device
    memory_device_map = args.memory_device_map or args.memory_device

    print(
        f"Initialize {backend_adapter.get_model_family()} main model on device_map={main_device_map}: {model_path}"
    )
    tokenizer, model, image_processor = backend_adapter.load_generation_model(
        model_path,
        main_device_map,
        args.hf_local_files_only,
        loader_model_name=loader_name,
    )
    image_processor = backend_adapter.build_image_processor(model, image_processor)

    if args.inference_policy == "equal_sample":
        print("Equal-sample baseline: skip StreamChat memory-update and text-retrieval model loading.")
        return {
            "backend_adapter": backend_adapter,
            "tokenizer": tokenizer,
            "model": model,
            "model_memory": model,
            "summary_model": None,
            "summary_tokenizer": None,
            "image_processor": image_processor,
            "embedding_tokenizer": None,
            "embedding_model": None,
        }

    separate_omni_memory_model = (
        backend_adapter.get_model_family() == "qwen3_omni"
        and os.environ.get("STREAMCHAT_QWEN_OMNI_SEPARATE_MEMORY_MODEL", "").strip() == "1"
    )
    if backend_adapter.get_model_family() in {"qwen3_5", "qwen3_omni", "gemma4_omni"} and not separate_omni_memory_model:
        print(
            f"Reuse {backend_adapter.get_model_family()} main model for memory updates "
            f"to avoid loading a second full multimodal checkpoint."
        )
        model_memory = model
    else:
        print(
            f"Initialize {backend_adapter.get_model_family()} memory-update model on device_map={memory_device_map}: {model_path}"
        )
        model_memory = backend_adapter.load_memory_model(
            model_path,
            memory_device_map,
            args.hf_local_files_only,
            loader_model_name=loader_name,
        )

    if summary_model_path:
        print(f"Initialize text summary model on device_map={args.summary_device_map}: {summary_model_path}")
        summary_tokenizer = AutoTokenizer.from_pretrained(
            summary_model_path,
            trust_remote_code=True,
            local_files_only=args.hf_local_files_only,
        )
        summary_model = AutoModelForCausalLM.from_pretrained(
            summary_model_path,
            torch_dtype="auto",
            device_map=args.summary_device_map,
            trust_remote_code=True,
            local_files_only=args.hf_local_files_only,
        )
        summary_model.eval()
        if summary_tokenizer.pad_token_id is None and summary_tokenizer.eos_token_id is not None:
            summary_tokenizer.pad_token = summary_tokenizer.eos_token
    else:
        print("Reuse main/memory model for parent long-memory summaries.")
        summary_tokenizer = None
        summary_model = None

    print(f"Initialize embedding model on {main_device}: {embedding_model_id}")
    embedding_tokenizer = AutoTokenizer.from_pretrained(
        embedding_model_id,
        local_files_only=args.hf_local_files_only,
    )
    embedding_model = AutoModel.from_pretrained(
        embedding_model_id,
        local_files_only=args.hf_local_files_only,
    ).to(main_device)
    return {
        "backend_adapter": backend_adapter,
        "tokenizer": tokenizer,
        "model": model,
        "model_memory": model_memory,
        "summary_model": summary_model,
        "summary_tokenizer": summary_tokenizer,
        "image_processor": image_processor,
        "embedding_tokenizer": embedding_tokenizer,
        "embedding_model": embedding_model,
    }


def answer_input_token_counts(answer_generation_timing: Dict[str, Any]) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    def to_int(value: Any) -> Optional[int]:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return int(value)
        return None

    text_tokens = to_int(
        answer_generation_timing.get("text_token_count", answer_generation_timing.get("input_token_count"))
    )
    memory_tokens = to_int(answer_generation_timing.get("memory_token_count"))
    total_tokens = to_int(answer_generation_timing.get("total_context_tokens"))
    if total_tokens is None and (text_tokens is not None or memory_tokens is not None):
        total_tokens = int(text_tokens or 0) + int(memory_tokens or 0)
        answer_generation_timing.setdefault("total_context_tokens", float(total_tokens))
    return text_tokens, memory_tokens, total_tokens


def replay_dialogue(
    row: Dict[str, Any],
    video_path: Path,
    models: Dict[str, Any],
    args: argparse.Namespace,
    paths: Dict[str, Path],
    asr_model: Any = None,
) -> Dict[str, Any]:
    backend_adapter: ModelBackendAdapter = models["backend_adapter"]
    tokenizer = models["tokenizer"]
    model = models["model"]
    model_memory = models["model_memory"]
    summary_model = models["summary_model"]
    summary_tokenizer = models["summary_tokenizer"]
    image_processor = models["image_processor"]
    embedding_tokenizer = models["embedding_tokenizer"]
    embedding_model = models["embedding_model"]
    stream_args = make_streamchat_args(args, paths)
    streamchat.args = stream_args

    dataset_id = str(row.get("id") or row.get("video_id") or "unknown")
    safe_id = "".join(c if c.isalnum() or c in "._-" else "_" for c in dataset_id)[:180]
    memory_path = paths["memory_dir"] / f"{safe_id}.json"
    stream_args.memory_file = memory_path.name
    memory_config = build_memory_config(args, stream_args, memory_path)

    if not paths["streamchat_turn_file"].exists():
        write_json(paths["streamchat_turn_file"], [])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_rate = float(cap.get(cv2.CAP_PROP_FPS)) or 1.0

    turns = [turn for turn in row.get("dialogue", []) if isinstance(turn, dict)]
    time_line = [coerce_time(turn.get("timestamp")) for turn in turns]
    if any(t is None for t in time_line):
        raise RuntimeError(f"Missing timestamp in dialogue: {dataset_id}")

    frame_line = [0.0] + [float(t) for t in time_line if t is not None]
    turn_segments = build_turn_segments(frame_line[1:], dataset_id)
    long_memory_tree = None
    asr_text_memory_tree: Optional[List[AsrTextMemoryNode]] = None
    short_memory_buffer = None
    previous_audio_context: Optional[Dict[str, Any]] = None
    saved_audio_memory_keys: set[str] = set()
    turn_results: List[Dict[str, Any]] = []
    direct_dialogue_history: List[Dict[str, str]] = []

    try:
        for turn, (start_t, end_t, reuse_existing_segment) in zip(turns, turn_segments):
            question = str(turn.get("q", "")).strip()
            reference = str(turn.get("a", "")).strip()
            started = time.time()
            video_processing_sec = 0.0
            memory_update_sec = 0.0
            inference_response_sec = 0.0
            post_answer_memory_update_sec = 0.0
            visual_feature_bank_for_short_memory: Optional[List[Any]] = None

            video_stage_started = time.time()
            audio_context_set = False
            if end_t > start_t and not reuse_existing_segment:

                def run_video() -> List[Any]:
                    return streamchat.video_reader_thread_with_embedding(
                        cap,
                        total_frames,
                        frame_rate,
                        image_processor,
                        model,
                        start_t,
                        end_t,
                        args.main_device,
                        args.sample_rate,
                        chunk_size=args.chunk_size,
                        frame_selection_mode=args.frame_selection_mode,
                        optical_flow_threshold=args.optical_flow_threshold,
                        optical_flow_min_frames=args.optical_flow_min_frames,
                        optical_flow_max_frames=args.optical_flow_max_frames,
                        backend_adapter=backend_adapter,
                    )

                if args.enable_audio_asr:

                    def run_asr_for_segment() -> Dict[str, Any]:
                        use_streaming_bucket_asr = (
                            bool(args.asr_per_time_bucket) and args.memory_leaf_mode == "asr_segment"
                        )
                        if use_streaming_bucket_asr:
                            ctx = transcribe_segment_time_buckets(
                                video_path, start_t, end_t, args, paths, asr_model
                            )
                            if ctx.get("from_streaming_time_buckets"):
                                print(
                                    "[ASR] streaming time buckets "
                                    f"segment={start_t:.2f}->{end_t:.2f}s "
                                    f"n_buckets={ctx.get('num_time_buckets')} "
                                    f"chars={len(ctx.get('text', '') or '')}"
                                )
                        else:
                            ctx = transcribe_segment(video_path, start_t, end_t, args, paths, asr_model)
                        ctx["turn_segment_start"] = start_t
                        ctx["turn_segment_end"] = end_t
                        ctx["max_context_chars"] = args.audio_max_context_chars
                        ctx["max_context_tokens"] = args.audio_max_context_tokens
                        ctx["memory_max_chars"] = args.audio_memory_max_chars
                        return ctx

                    if args.disable_visual_input:
                        feature_bank = []
                        visual_feature_bank_for_short_memory = []
                        audio_context = run_asr_for_segment()
                    elif args.parallel_asr_video:
                        with ThreadPoolExecutor(max_workers=2) as executor:
                            fut_v = executor.submit(run_video)
                            fut_a = executor.submit(run_asr_for_segment)
                            feature_bank = fut_v.result()
                            visual_feature_bank_for_short_memory = feature_bank
                            audio_context = fut_a.result()
                    else:
                        feature_bank = run_video()
                        visual_feature_bank_for_short_memory = feature_bank
                        audio_context = run_asr_for_segment()
                    audio_context_set = True
                    if audio_context.get("text"):
                        previous_audio_context = audio_context
                else:
                    if args.disable_visual_input:
                        feature_bank = []
                        visual_feature_bank_for_short_memory = []
                    else:
                        feature_bank = run_video()
                        visual_feature_bank_for_short_memory = feature_bank
            else:
                feature_bank = []

            if args.enable_audio_asr:
                if audio_context_set:
                    pass
                elif previous_audio_context is not None:
                    audio_context = dict(previous_audio_context)
                    audio_context["turn_segment_start"] = start_t
                    audio_context["turn_segment_end"] = end_t
                    audio_context["duration_sec"] = round(max(0.0, end_t - start_t), 3)
                    audio_context["reused_from_previous_segment"] = True
                    audio_context["same_timestamp_reuse"] = bool(reuse_existing_segment)
                    audio_context["max_context_chars"] = args.audio_max_context_chars
                    audio_context["max_context_tokens"] = args.audio_max_context_tokens
                    audio_context["memory_max_chars"] = args.audio_memory_max_chars
                else:
                    audio_context = transcribe_segment(video_path, start_t, end_t, args, paths, asr_model)
                    audio_context["turn_segment_start"] = start_t
                    audio_context["turn_segment_end"] = end_t
                    audio_context["max_context_chars"] = args.audio_max_context_chars
                    audio_context["max_context_tokens"] = args.audio_max_context_tokens
                    audio_context["memory_max_chars"] = args.audio_memory_max_chars
            else:
                audio_context = {"enabled": False, "text": "", "segments": []}
            video_processing_sec = time.time() - video_stage_started

            memory_stage_started = time.time()
            long_memory_audio_chunks: List[Dict[str, Any]] = []
            short_memory_audio_chunks: List[Dict[str, Any]] = []
            audio_chunk_texts: List[str] = []
            memory_leaf_feature_chunks: Optional[List[List[Any]]] = None
            short_memory_source: Optional[List[Any]] = None
            asr_text_long_memory_debug: Dict[str, Any] = {
                "enabled": False,
                "tree_type": None,
                "reason": "visual_streamchat_path",
            }
            if (
                (args.omni_long_memory_audio or args.omni_short_memory_audio)
                and backend_adapter.supports_audio_memory()
                and feature_bank
                and end_t > start_t
            ):
                raw_visual_feature_bank = visual_feature_bank_for_short_memory or feature_bank
                if args.omni_long_memory_audio:
                    (
                        unified_long_feature_bank,
                        memory_leaf_feature_chunks,
                        long_memory_audio_chunks,
                    ) = build_omni_audio_visual_feature_bank(
                        video_path,
                        start_t,
                        end_t,
                        raw_visual_feature_bank,
                        args,
                        paths,
                        backend_adapter,
                        model_memory,
                        image_processor,
                    )
                    audio_chunk_texts = [
                        (
                            "Integrated audio-visual memory description:\n"
                            f"Caption: {str(item.get('description') or '').strip()}"
                        )
                        for item in long_memory_audio_chunks
                    ]
                    if unified_long_feature_bank:
                        feature_bank = unified_long_feature_bank
                    else:
                        print("[Omni][audio_memory] no unified audio-visual leaves; fallback to visual chunks")
                        feature_bank = raw_visual_feature_bank
                        memory_leaf_feature_chunks = None
                else:
                    feature_bank = raw_visual_feature_bank

                if args.omni_short_memory_audio:
                    (
                        short_memory_source,
                        short_memory_audio_chunks,
                    ) = build_omni_short_audio_visual_feature_bank(
                        video_path,
                        start_t,
                        end_t,
                        raw_visual_feature_bank,
                        args,
                        paths,
                        backend_adapter,
                        model_memory,
                        image_processor,
                    )
                    if not short_memory_source:
                        short_memory_source = raw_visual_feature_bank
                else:
                    short_memory_source = raw_visual_feature_bank
                print(
                    "[Omni][audio_memory] "
                    f"feature_bank_units={len(feature_bank)} "
                    f"leaf_chunks={len(memory_leaf_feature_chunks or [])} "
                    f"with_audio={sum(1 for item in long_memory_audio_chunks if item.get('has_audio_feature'))} "
                    f"with_description={sum(1 for text in audio_chunk_texts if text)} "
                    f"short_units={len(short_memory_source or [])} "
                    f"short_with_audio={sum(1 for item in short_memory_audio_chunks if item.get('has_audio_feature'))} "
                    f"short_audio_enabled={bool(args.omni_short_memory_audio)}"
                )
            elif args.enable_audio_asr and args.audio_context_mode in {"memory", "both"} and feature_bank:
                if args.memory_leaf_mode == "asr_segment":
                    (
                        memory_leaf_feature_chunks,
                        audio_chunk_texts,
                        long_memory_audio_chunks,
                    ) = build_asr_segment_memory_units(
                        audio_context,
                        start_t,
                        end_t,
                        feature_bank,
                        args.audio_long_memory_max_chars,
                        num_time_chunks=args.memory_leaf_time_chunks,
                    )
                    if not memory_leaf_feature_chunks:
                        memory_leaf_feature_chunks = None
                        print("[ASR][long_memory_build] no ASR-aligned leaves; fallback to visual chunks")
                if memory_leaf_feature_chunks is None:
                    audio_chunk_texts = build_chunk_audio_snippets(
                        audio_context,
                        start_t,
                        end_t,
                        len(feature_bank),
                        args.chunk_size,
                        args.audio_long_memory_max_chars,
                    )
                    long_memory_audio_chunks = [
                        {
                            "chunk_index": chunk_idx,
                            "chars": len(audio_text),
                            "preview": audio_text[:160],
                        }
                        for chunk_idx, audio_text in enumerate(audio_chunk_texts)
                        if audio_text
                    ]
                print(
                    "[ASR][long_memory_build] "
                    f"mode={args.memory_leaf_mode} leaves={len(audio_chunk_texts)} "
                    f"injected={len(long_memory_audio_chunks)}"
                )
                if long_memory_audio_chunks:
                    print(f"[ASR][long_memory_build] preview: {long_memory_audio_chunks[0]['preview']}")

            memory_feature_budget_stats: Dict[str, Any] = {
                "enabled": args.memory_update_max_features > 0,
                "old_features": len(feature_bank),
                "new_features": len(feature_bank),
                "old_leaf_features": None,
                "new_leaf_features": None,
            }
            if feature_bank and args.memory_update_max_features > 0:
                (
                    feature_bank,
                    memory_leaf_feature_chunks,
                    short_memory_source,
                    memory_feature_budget_stats,
                ) = cap_memory_update_features(
                    feature_bank,
                    memory_leaf_feature_chunks,
                    short_memory_source,
                    args.memory_update_max_features,
                )
                if memory_feature_budget_stats["new_features"] != memory_feature_budget_stats["old_features"]:
                    print(
                        "[online_budget][memory_update] "
                        f"features {memory_feature_budget_stats['old_features']} -> "
                        f"{memory_feature_budget_stats['new_features']} "
                        f"max={args.memory_update_max_features} "
                        f"leaf_counts={memory_feature_budget_stats.get('new_leaf_features')}"
                    )

            if args.disable_visual_input:
                if args.enable_audio_asr and args.audio_context_mode in {"memory", "both"}:
                    asr_text_memory_tree, asr_text_long_memory_debug = update_asr_text_memory_tree(
                        asr_text_memory_tree,
                        audio_context,
                        start_t,
                        end_t,
                        args,
                        embedding_model,
                        embedding_tokenizer,
                    )
                else:
                    asr_text_long_memory_debug = {
                        "enabled": False,
                        "tree_type": "asr_text_long_memory",
                        "reason": "audio_memory_disabled_or_no_asr",
                        "tree_root_count": len(asr_text_memory_tree or []),
                        "tree_depth_counts": count_nodes_by_depth_local(asr_text_memory_tree or []),
                    }
            elif feature_bank:
                long_memory_tree, short_memory_buffer = streamchat.updating_memory_buffer(
                    feature_bank,
                    long_memory_tree,
                    model_memory,
                    tokenizer,
                    args.multi_modal_memory,
                    short_window=args.short_window,
                    remember_window=args.remember_window,
                    tau=args.tau,
                    compress_rate=args.compress_rate,
                    chunk_size=args.chunk_size,
                    num_clusters=args.num_clusters,
                    interval=args.interval,
                    audio_chunk_texts=audio_chunk_texts,
                    memory_leaf_feature_chunks=memory_leaf_feature_chunks,
                    short_memory_source=short_memory_source,
                    backend_adapter=backend_adapter,
                    text_summarizer_model=summary_model,
                    text_summarizer_tokenizer=summary_tokenizer,
                )
            elif long_memory_tree is not None and short_memory_buffer is not None:
                if reuse_existing_segment:
                    print(
                        "Reuse existing visual memory for repeated timestamp "
                        f"segment {start_t}->{end_t}"
                    )
                else:
                    print(f"Reuse existing visual memory for zero-length segment {start_t}->{end_t}")
            else:
                raise RuntimeError(f"No feature extracted for segment {start_t}->{end_t}")

            audio_memory_saved = False
            if args.audio_context_mode in {"memory", "both"}:
                audio_memory_saved = save_audio_observation_memory(
                    memory_config, stream_args, audio_context, saved_audio_memory_keys
                )
            memory_update_sec = time.time() - memory_stage_started

            inference_stage_started = time.time()
            context_management_sec = 0.0
            managed_dialogue_context = ""
            injected_dialogue_context = ""
            dialogue_context_manager_debug: Optional[Dict[str, Any]] = None
            direct_dialogue_history_text = format_direct_dialogue_history(direct_dialogue_history)
            inference_question = build_audio_augmented_question(
                question, audio_context, args.audio_context_mode, tokenizer
            )
            short_memory_subtitle_in_prompt = False
            if inference_question == question and args.short_memory_subtitle_mode == "prompt":
                inference_question = build_short_memory_subtitle_question(
                    question,
                    audio_context,
                    args.short_memory_subtitle_mode,
                    tokenizer,
                )
                short_memory_subtitle_in_prompt = inference_question != question

            use_direct_ctxmgr = (
                args.dialogue_context_mode in {"gt", "self"}
                and args.dialogue_context_manager == "selective"
            )
            use_raw_dialogue_context = (
                args.dialogue_context_mode == "self"
                and args.dialogue_context_manager == "none"
                and bool(direct_dialogue_history_text)
            )
            if use_direct_ctxmgr and direct_dialogue_history_text:
                context_started = time.time()
                managed_dialogue_context, dialogue_context_manager_debug = manage_dialogue_context(
                    backend_adapter=backend_adapter,
                    model=model,
                    tokenizer=tokenizer,
                    dialogue_history_text=direct_dialogue_history_text,
                    question=question,
                    max_new_tokens=max(1, int(args.dialogue_context_manager_max_new_tokens)),
                    max_chars=max(0, int(args.dialogue_context_manager_max_chars)),
                )
                context_management_sec = time.time() - context_started
                injected_dialogue_context = managed_dialogue_context
            elif use_direct_ctxmgr:
                dialogue_context_manager_debug = {
                    "enabled": True,
                    "skipped": "empty_dialogue_history",
                    "dialogue_history_chars": 0,
                    "managed_context_chars": 0,
                }
            elif use_raw_dialogue_context:
                injected_dialogue_context = cap_dialogue_context_chars(
                    direct_dialogue_history_text,
                    max(0, int(args.dialogue_context_manager_max_chars)),
                )
                dialogue_context_manager_debug = {
                    "enabled": False,
                    "mode": "raw_history",
                    "context_source": "direct_dialogue_history_raw",
                    "dialogue_history_chars": len(direct_dialogue_history_text),
                    "raw_context_chars": len(injected_dialogue_context),
                    "raw_context_max_chars": max(0, int(args.dialogue_context_manager_max_chars)),
                    "managed_context_chars": 0,
                }

            # Every history setting answers through the direct-context path, so the only difference
            # between settings is the injected dialogue context (empty for "none" and for the first
            # turn). StreamChat's text-memory retrieval is not used for answering.
            use_direct_dialogue_context = args.dialogue_context_mode in {"self", "gt", "none"}
            if use_direct_dialogue_context and dialogue_context_manager_debug is None:
                dialogue_context_manager_debug = {
                    "enabled": False,
                    "mode": "no_dialogue_context",
                    "dialogue_context_mode": args.dialogue_context_mode,
                    "managed_context_chars": 0,
                }

            answer_generation_timing: Dict[str, Any] = {}
            if args.disable_visual_input:
                output, text_memory_retrieval = inference_with_asr_text_memory(
                    asr_text_memory_tree,
                    model,
                    tokenizer,
                    embedding_model,
                    embedding_tokenizer,
                    args,
                    paths,
                    question,
                    audio_context,
                    injected_dialogue_context,
                    dialogue_context_manager_debug or {},
                    reference,
                    "collected_multiturn",
                    end_t,
                    backend_adapter,
                    answer_timing=answer_generation_timing,
                )
            elif use_direct_dialogue_context:
                output, text_memory_retrieval = inference_with_direct_dialogue_context(
                    long_memory_tree,
                    short_memory_buffer,
                    frame_rate,
                    model,
                    embedding_model,
                    tokenizer,
                    embedding_tokenizer,
                    frame_line[1:],
                    args,
                    paths,
                    inference_question,
                    injected_dialogue_context,
                    dialogue_context_manager_debug or {},
                    reference,
                    "collected_multiturn",
                    end_t,
                    backend_adapter,
                    answer_timing=answer_generation_timing,
                )
            elif inference_question != question:
                output, text_memory_retrieval = inference_with_separate_retrieval_question(
                    long_memory_tree,
                    short_memory_buffer,
                    frame_rate,
                    model,
                    embedding_model,
                    tokenizer,
                    embedding_tokenizer,
                    frame_line[1:],
                    args,
                    memory_config,
                    stream_args,
                    paths,
                    question,
                    inference_question,
                    reference,
                    "collected_multiturn",
                    end_t,
                    backend_adapter,
                    answer_timing=answer_generation_timing,
                )
            else:
                output, text_memory_retrieval = streamchat.inference_thread_with_memory_and_dialogue_retrival_test(
                    long_memory_tree,
                    short_memory_buffer,
                    frame_rate,
                    model,
                    embedding_model,
                    tokenizer,
                    embedding_tokenizer,
                    frame_line[1:],
                    args.num_frames,
                    args.conv_mode,
                    None,
                    memory_config,
                    stream_args,
                    str(paths["streamchat_turn_file"]),
                    question,
                    reference,
                    "collected_multiturn",
                    end_t,
                    args.ppl,
                    backend_adapter=backend_adapter,
                    answer_timing=answer_generation_timing,
                )

            inference_response_sec = time.time() - inference_stage_started
            raw_output_for_record = output
            output = clean_answer_generation(raw_output_for_record)

            post_answer_stage_started = time.time()
            context_answer = None
            if args.dialogue_context_mode == "self":
                context_answer = output
            elif args.dialogue_context_mode == "gt":
                context_answer = reference
            if context_answer is not None:
                direct_dialogue_history.append({"question": question, "answer": str(context_answer or "")})
            saved_text_memory = False
            if (
                memory_config["user_name"]
                and context_answer is not None
                and not (args.dialogue_context_manager == "selective")
                and not (
                    args.dialogue_context_mode == "self"
                    and args.dialogue_context_manager == "none"
                )
            ):
                memory_config["memory"] = save_local_memory(
                    memory_config["memory"],
                    [[question, context_answer]],
                    memory_config["user_name"],
                    stream_args,
                )
                saved_text_memory = True
            refresh_memory_config(memory_config, stream_args)
            post_answer_memory_update_sec = time.time() - post_answer_stage_started

            stream_interval_sec = 0.0 if reuse_existing_segment else max(0.0, float(end_t) - float(start_t))
            pre_question_compute_sec = video_processing_sec + memory_update_sec
            stream_residual_precompute_sec = max(0.0, pre_question_compute_sec - stream_interval_sec)
            online_response_sec = inference_response_sec + stream_residual_precompute_sec
            stream_residual_parallel_memory_update_sec = max(
                0.0,
                max(video_processing_sec, memory_update_sec) - stream_interval_sec,
            )
            online_rpd_background_wait_sec = max(
                stream_residual_parallel_memory_update_sec,
                context_management_sec,
            )
            answer_first_token_sec = answer_generation_timing.get("first_token_sec")
            answer_full_generate_sec = answer_generation_timing.get("full_generate_sec")
            (
                answer_input_text_tokens,
                answer_input_memory_tokens,
                answer_input_total_context_tokens,
            ) = answer_input_token_counts(answer_generation_timing)
            if isinstance(answer_full_generate_sec, (int, float)):
                inference_before_answer_sec = max(
                    0.0,
                    inference_response_sec - context_management_sec - float(answer_full_generate_sec),
                )
            else:
                inference_before_answer_sec = None
            if isinstance(answer_first_token_sec, (int, float)) and inference_before_answer_sec is not None:
                online_rpd_first_token_sec = (
                    online_rpd_background_wait_sec
                    + inference_before_answer_sec
                    + float(answer_first_token_sec)
                )
                serial_first_token_rpd_sec = (
                    stream_residual_precompute_sec
                    + context_management_sec
                    + inference_before_answer_sec
                    + float(answer_first_token_sec)
                )
            else:
                online_rpd_first_token_sec = None
                serial_first_token_rpd_sec = None
            online_response_parallel_sec = (
                online_rpd_background_wait_sec
                + max(0.0, inference_response_sec - context_management_sec)
            )
            rounded_answer_generation_timing = {
                key: (round(float(value), 3) if isinstance(value, (int, float)) and not isinstance(value, bool) else value)
                for key, value in answer_generation_timing.items()
            }

            turn_results.append(
                {
                    "turn": turn.get("turn"),
                    "segment_start": start_t,
                    "segment_end": end_t,
                    "question": question,
                    "reference_answer": reference,
                    "prediction": output,
                    "raw_prediction": raw_output_for_record if raw_output_for_record != output else None,
                    "prediction_cleaned": raw_output_for_record != output,
                    "text_memory_retrieval": text_memory_retrieval,
                    "disable_visual_input": bool(args.disable_visual_input),
                    "input_ablation": (
                        "asr_only"
                        if args.disable_visual_input and args.enable_audio_asr
                        else "text_only"
                        if args.disable_visual_input
                        else "visual_only"
                        if not args.enable_audio_asr
                        else "mixed_av"
                    ),
                    "audio_transcript": audio_context.get("text", ""),
                    "audio_segments": audio_context.get("segments", []),
                    "audio_context_mode": args.audio_context_mode,
                    "short_memory_subtitle_mode": args.short_memory_subtitle_mode,
                    "short_memory_subtitle_in_prompt": short_memory_subtitle_in_prompt,
                    "audio_memory_saved": audio_memory_saved,
                    "audio_long_memory_chunks": long_memory_audio_chunks,
                    "audio_short_memory_chunks": short_memory_audio_chunks,
                    "asr_text_long_memory_debug": asr_text_long_memory_debug,
                    "audio_reused_from_previous_segment": audio_context.get(
                        "reused_from_previous_segment", False
                    ),
                    "audio_asr_segment_start": audio_context.get("start"),
                    "audio_asr_segment_end": audio_context.get("end"),
                    "audio_turn_segment_start": audio_context.get("turn_segment_start"),
                    "audio_turn_segment_end": audio_context.get("turn_segment_end"),
                    "dialogue_context_mode": args.dialogue_context_mode,
                    "dialogue_context_manager": args.dialogue_context_manager,
                    "dialogue_history_turns": len(direct_dialogue_history) - (1 if context_answer is not None else 0),
                    "dialogue_context_raw_chars": len(direct_dialogue_history_text),
                    "dialogue_context_managed_chars": len(managed_dialogue_context),
                    "dialogue_context_injected_chars": len(injected_dialogue_context),
                    "dialogue_context_injected_budget_chars": max(
                        0, int(args.dialogue_context_manager_max_chars)
                    ),
                    "dialogue_context_manager_debug": dialogue_context_manager_debug,
                    "dialogue_context_saved_to_text_memory": saved_text_memory,
                    "memory_update_feature_budget": memory_feature_budget_stats,
                    "video_processing_sec": round(video_processing_sec, 3),
                    "memory_update_sec": round(memory_update_sec, 3),
                    "pre_question_compute_sec": round(pre_question_compute_sec, 3),
                    "stream_interval_sec": round(stream_interval_sec, 3),
                    "stream_hidden_precompute_sec": round(min(pre_question_compute_sec, stream_interval_sec), 3),
                    "stream_residual_precompute_sec": round(stream_residual_precompute_sec, 3),
                    "stream_residual_parallel_memory_update_sec": round(stream_residual_parallel_memory_update_sec, 3),
                    "online_rpd_background_wait_sec": round(online_rpd_background_wait_sec, 3),
                    "context_management_sec": round(context_management_sec, 3),
                    "inference_response_sec": round(inference_response_sec, 3),
                    "inference_before_answer_sec": (
                        round(inference_before_answer_sec, 3)
                        if isinstance(inference_before_answer_sec, (int, float))
                        else None
                    ),
                    "answer_first_token_sec": (
                        round(float(answer_first_token_sec), 3)
                        if isinstance(answer_first_token_sec, (int, float))
                        else None
                    ),
                    "answer_full_generate_sec": (
                        round(float(answer_full_generate_sec), 3)
                        if isinstance(answer_full_generate_sec, (int, float))
                        else None
                    ),
                    "generation_sec": (
                        round(float(answer_full_generate_sec), 3)
                        if isinstance(answer_full_generate_sec, (int, float))
                        else None
                    ),
                    "answer_generation_sec": (
                        round(float(answer_full_generate_sec), 3)
                        if isinstance(answer_full_generate_sec, (int, float))
                        else None
                    ),
                    "answer_input_text_tokens": answer_input_text_tokens,
                    "answer_input_memory_tokens": answer_input_memory_tokens,
                    "answer_input_total_context_tokens": answer_input_total_context_tokens,
                    "online_rpd_first_token_sec": (
                        round(online_rpd_first_token_sec, 3)
                        if isinstance(online_rpd_first_token_sec, (int, float))
                        else None
                    ),
                    "serial_first_token_rpd_sec": (
                        round(serial_first_token_rpd_sec, 3)
                        if isinstance(serial_first_token_rpd_sec, (int, float))
                        else None
                    ),
                    "online_response_parallel_sec": round(online_response_parallel_sec, 3),
                    "answer_generation_timing": rounded_answer_generation_timing,
                    "online_response_sec": round(online_response_sec, 3),
                    "post_answer_memory_update_sec": round(post_answer_memory_update_sec, 3),
                    "elapsed_sec": round(time.time() - started, 3),
                    "used_original_streamchat_logic": not bool(args.disable_visual_input),
                    "used_asr_text_long_memory": bool(args.disable_visual_input and args.enable_audio_asr),
                }
            )
            torch.cuda.empty_cache()
    finally:
        cap.release()

    return {
        "dataset_id": row.get("id"),
        "video_id": row.get("video_id"),
        "video_path": str(video_path),
        "run_timestamp": row.get("run_timestamp"),
        "selection_modes": row.get("selection_modes"),
        "best_iteration": row.get("best_iteration"),
        "reward": row.get("reward"),
        "combined_score": row.get("combined_score"),
        "num_turns": len(turn_results),
        "streaming_policy": "original_streamchat_segment_memory",
        "turns": turn_results,
    }


def replay_equal_sample_dialogue(
    row: Dict[str, Any],
    video_path: Path,
    models: Dict[str, Any],
    args: argparse.Namespace,
    paths: Dict[str, Path],
    asr_model: Any = None,
) -> Dict[str, Any]:
    backend_adapter: ModelBackendAdapter = models["backend_adapter"]
    tokenizer = models["tokenizer"]
    model = models["model"]

    dataset_id = str(row.get("id") or row.get("video_id") or "unknown")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_rate = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 1.0

    turns = [turn for turn in row.get("dialogue", []) if isinstance(turn, dict)]
    time_line = [coerce_time(turn.get("timestamp")) for turn in turns]
    if any(t is None for t in time_line):
        raise RuntimeError(f"Missing timestamp in dialogue: {dataset_id}")
    frame_line = [0.0] + [float(t) for t in time_line if t is not None]
    turn_segments = build_turn_segments(frame_line[1:], dataset_id)
    turn_results: List[Dict[str, Any]] = []
    direct_dialogue_history: List[Dict[str, str]] = []

    try:
        for turn, (segment_start, segment_end, reuse_existing_segment) in zip(turns, turn_segments):
            question = str(turn.get("q", "")).strip()
            reference = str(turn.get("a", "")).strip()
            started = time.time()

            context_management_sec = 0.0
            managed_dialogue_context = ""
            injected_dialogue_context = ""
            dialogue_context_manager_debug: Optional[Dict[str, Any]] = None
            direct_dialogue_history_text = format_direct_dialogue_history(direct_dialogue_history)
            use_direct_ctxmgr = (
                args.dialogue_context_mode in {"gt", "self"}
                and args.dialogue_context_manager == "selective"
            )
            use_raw_dialogue_context = (
                args.dialogue_context_mode == "self"
                and args.dialogue_context_manager == "none"
                and bool(direct_dialogue_history_text)
            )
            if use_direct_ctxmgr and direct_dialogue_history_text:
                context_started = time.time()
                managed_dialogue_context, dialogue_context_manager_debug = manage_dialogue_context(
                    backend_adapter=backend_adapter,
                    model=model,
                    tokenizer=tokenizer,
                    dialogue_history_text=direct_dialogue_history_text,
                    question=question,
                    max_new_tokens=max(1, int(args.dialogue_context_manager_max_new_tokens)),
                    max_chars=max(0, int(args.dialogue_context_manager_max_chars)),
                )
                context_management_sec = time.time() - context_started
                injected_dialogue_context = managed_dialogue_context
            elif use_direct_ctxmgr:
                dialogue_context_manager_debug = {
                    "enabled": True,
                    "skipped": "empty_dialogue_history",
                    "dialogue_history_chars": 0,
                    "managed_context_chars": 0,
                }
            elif use_raw_dialogue_context:
                injected_dialogue_context = cap_dialogue_context_chars(
                    direct_dialogue_history_text,
                    max(0, int(args.dialogue_context_manager_max_chars)),
                )
                dialogue_context_manager_debug = {
                    "enabled": False,
                    "mode": "raw_history",
                    "context_source": "direct_dialogue_history_raw",
                    "dialogue_history_chars": len(direct_dialogue_history_text),
                    "raw_context_chars": len(injected_dialogue_context),
                    "raw_context_max_chars": max(0, int(args.dialogue_context_manager_max_chars)),
                    "managed_context_chars": 0,
                }
            generation_question = (
                prepend_managed_context(question, managed_dialogue_context)
                if use_direct_ctxmgr
                else prepend_raw_dialogue_context(
                    question,
                    direct_dialogue_history_text,
                    max(0, int(args.dialogue_context_manager_max_chars)),
                )
                if use_raw_dialogue_context
                else question
            )

            evidence_started = time.time()
            if args.equal_sample_scope == "prefix":
                sample_start = 0.0
                sample_end = float(segment_end)
            else:
                sample_start = float(segment_start)
                sample_end = float(segment_end)
            if sample_end <= sample_start:
                sample_start = max(0.0, sample_end - 1.0)

            if args.disable_visual_input:
                images = []
                sampled_timestamps = []
                sampled_frame_indices = []
                sampled_windows = []
                answer_sample_indices = []
                answer_images = []
                answer_timestamps = []
                answer_windows = []
                answer_audio_windows = [(float(sample_start), float(sample_end))]
                answer_frame_indices = []
            else:
                images, sampled_timestamps, sampled_frame_indices, sampled_windows = sample_equal_frame_images(
                    cap,
                    total_frames,
                    frame_rate,
                    sample_start,
                    sample_end,
                    args.num_frames,
                )
                if not images:
                    raise RuntimeError(
                        f"No frames sampled for equal_sample baseline {dataset_id}: {sample_start}->{sample_end}"
                    )
                answer_sample_indices = uniform_index_budget(len(images), int(args.equal_sample_answer_frames or 0))
                answer_images = [images[idx] for idx in answer_sample_indices]
                answer_timestamps = [sampled_timestamps[idx] for idx in answer_sample_indices]
                answer_windows = [sampled_windows[idx] for idx in answer_sample_indices]
                answer_audio_windows = build_timestamp_audio_windows(
                    answer_timestamps,
                    sample_start,
                    sample_end,
                    args,
                )
                answer_frame_indices = [sampled_frame_indices[idx] for idx in answer_sample_indices]

            audio_context = {"enabled": False, "text": "", "segments": []}
            transcript = ""
            aligned_transcript_snippets: List[Dict[str, Any]] = []
            transcript_mode = str(getattr(args, "equal_sample_transcript_mode", "auto") or "auto")
            use_equal_sample_transcript = (
                transcript_mode == "precomputed"
                or (transcript_mode == "auto" and args.equal_sample_mode in {"vision_transcript", "omni"})
            )
            if use_equal_sample_transcript:
                if args.disable_visual_input:
                    payload = slice_precomputed_asr(video_path, float(sample_start), float(sample_end), args)
                    transcript_text = str((payload or {}).get("text") or "").strip()
                    aligned_context = {
                        "text": transcript_text,
                        "segments": (payload or {}).get("segments") or [],
                        "snippets": [
                            {
                                "frame_index": None,
                                "timestamp": None,
                                "start": float(sample_start),
                                "end": float(sample_end),
                                "source_window": [float(sample_start), float(sample_end)],
                                "text": transcript_text,
                                "segments": (payload or {}).get("segments") or [],
                            }
                        ],
                        "window_mode": "full_sample_range_no_visual",
                    }
                else:
                    aligned_context = build_aligned_transcript_context(
                        video_path,
                        answer_timestamps,
                        answer_windows,
                        args,
                        sample_start,
                        sample_end,
                    )
                transcript = str(aligned_context.get("text") or "").strip()
                if args.audio_max_context_tokens:
                    transcript = tail_tokens(transcript, args.audio_max_context_tokens, tokenizer)
                else:
                    transcript = tail_text(transcript, args.audio_max_context_chars)
                aligned_transcript_snippets = aligned_context.get("snippets", [])
                audio_context = {
                    "enabled": True,
                    "text": transcript,
                    "segments": aligned_context.get("segments", []),
                    "aligned_transcript_snippets": aligned_transcript_snippets,
                    "aligned_window_mode": aligned_context.get("window_mode"),
                    "from_precomputed": True,
                    "asr_backend": "precomputed-whisper",
                }
                audio_context["turn_segment_start"] = segment_start
                audio_context["turn_segment_end"] = segment_end
                audio_context["max_context_chars"] = args.audio_max_context_chars
                audio_context["max_context_tokens"] = args.audio_max_context_tokens

            answer_generation_timing: Dict[str, Any] = {}
            output = ""
            memory = None
            if args.disable_visual_input:
                prompt = build_text_only_equal_sample_prompt(
                    generation_question,
                    transcript,
                    args,
                )
                evidence_prepare_sec = time.time() - evidence_started
                output = backend_adapter.generate_answer(
                    prompt,
                    model,
                    tokenizer,
                    None,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=args.num_beams,
                    max_new_tokens=args.baseline_max_new_tokens,
                    generation_timing=answer_generation_timing,
                )
                answer_generation_timing["disabled_visual_input"] = True
                answer_generation_timing["used_text_only_prompt"] = True
            elif args.equal_sample_mode == "omni":
                if not backend_adapter.supports_audio_memory():
                    raise RuntimeError("--equal-sample-mode omni requires a backend with native audio-visual input support")
                prompt = build_raw_omni_equal_sample_prompt(
                    generation_question,
                    sample_start,
                    sample_end,
                    transcript,
                )
                omni_memory_mode = os.environ.get(
                    "STREAMCHAT_EQUAL_SAMPLE_OMNI_MEMORY_MODE",
                    "raw_prompt",
                ).strip().lower()
                if omni_memory_mode in {"compressed", "memory", "embedding", "embeddings"}:
                    memory = build_equal_sample_omni_memory(
                        video_path,
                        answer_images,
                        answer_timestamps,
                        models,
                        args,
                        paths,
                    )
                    evidence_prepare_sec = time.time() - evidence_started
                    if memory is None:
                        raise RuntimeError(f"No baseline omni memory features for {dataset_id}")
                    output = backend_adapter.generate_answer(
                        prompt,
                        model,
                        tokenizer,
                        memory,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        num_beams=args.num_beams,
                        max_new_tokens=args.baseline_max_new_tokens,
                        generation_timing=answer_generation_timing,
                    )
                    answer_generation_timing["used_raw_multimodal_prompt"] = False
                    answer_generation_timing["used_compressed_omni_memory"] = True
                    answer_generation_timing["omni_memory_mode"] = omni_memory_mode
                else:
                    image_paths = save_equal_sample_images(
                        answer_images,
                        answer_timestamps,
                        dataset_id,
                        turn.get("turn"),
                        paths,
                    )
                    audio_paths = build_equal_sample_audio_clips(video_path, answer_audio_windows, args, paths)
                    evidence_prepare_sec = time.time() - evidence_started
                    answer_started = time.time()
                    output = backend_adapter.describe_audio_visual_clip(
                        image_paths,
                        audio_paths,
                        models["image_processor"],
                        model,
                        prompt,
                        max_new_tokens=args.baseline_max_new_tokens,
                        generation_timing=answer_generation_timing,
                    )
                    if not isinstance(answer_generation_timing.get("full_generate_sec"), (int, float)):
                        answer_generation_timing["full_generate_sec"] = time.time() - answer_started
                    if "first_token_sec" not in answer_generation_timing:
                        answer_generation_timing["first_token_sec"] = None
                    answer_generation_timing.update({
                        "max_new_tokens": float(args.baseline_max_new_tokens),
                        "used_raw_multimodal_prompt": True,
                        "used_compressed_omni_memory": False,
                        "omni_memory_mode": omni_memory_mode,
                    })
            else:
                visual_features = encode_equal_sample_visual_memory(answer_images, models, args)
                direct_memory_max_tokens = int(os.environ.get("STREAMCHAT_EQUAL_SAMPLE_MEMORY_MAX_TOKENS", "0") or "0")
                memory = merge_direct_features(
                    visual_features,
                    fallback_modality="video",
                    max_tokens=max(0, direct_memory_max_tokens),
                )
                evidence_prepare_sec = time.time() - evidence_started
                if memory is None:
                    raise RuntimeError(f"No baseline memory features for {dataset_id}")
                if (
                    args.equal_sample_prompt_template == "native_chat_template"
                    and backend_adapter.get_model_family() == "qwen3_5"
                ):
                    prompt = build_equal_sample_native_chat_prompt(
                        generation_question,
                        transcript,
                        backend_adapter,
                        model,
                        tokenizer,
                    )
                else:
                    prompt = build_equal_sample_prompt(
                        generation_question,
                        transcript,
                        args,
                        backend_adapter,
                        model,
                    )
                output = backend_adapter.generate_answer(
                    prompt,
                    model,
                    tokenizer,
                    memory,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=args.num_beams,
                    max_new_tokens=args.baseline_max_new_tokens,
                    generation_timing=answer_generation_timing,
                )
                answer_generation_timing["prompt_template"] = args.equal_sample_prompt_template

            raw_output_for_record = output
            output = clean_answer_generation(raw_output_for_record)
            if (
                not output
                and args.empty_answer_retry == "native_chat_template"
                and backend_adapter.get_model_family() == "qwen3_5"
            ):
                initial_timing = dict(answer_generation_timing)
                retry_timing: Dict[str, Any] = {}
                retry_prompt = build_equal_sample_native_chat_prompt(
                    generation_question,
                    transcript,
                    backend_adapter,
                    model,
                    tokenizer,
                )
                retry_max_new_tokens = min(
                    int(args.baseline_max_new_tokens),
                    max(1, int(args.empty_answer_retry_max_new_tokens)),
                )
                print(
                    "[qwen3_5][empty_retry] cleaned output was empty; "
                    "retrying with native chat template "
                    f"max_new_tokens={retry_max_new_tokens} enable_thinking=False"
                )
                retry_raw_output = backend_adapter.generate_answer(
                    retry_prompt,
                    model,
                    tokenizer,
                    memory,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=args.num_beams,
                    max_new_tokens=retry_max_new_tokens,
                    generation_timing=retry_timing,
                )
                retry_output = clean_answer_generation(retry_raw_output)
                initial_full_generate_sec = initial_timing.get("full_generate_sec")
                retry_first_token_sec = retry_timing.get("first_token_sec")
                retry_full_generate_sec = retry_timing.get("full_generate_sec")
                answer_generation_timing.clear()
                answer_generation_timing.update(retry_timing)
                answer_generation_timing.update(
                    {
                        "empty_answer_retry_mode": "native_chat_template",
                        "empty_answer_retry_used": True,
                        "empty_answer_retry_max_new_tokens": retry_max_new_tokens,
                        "initial_first_token_sec": initial_timing.get("first_token_sec"),
                        "initial_full_generate_sec": initial_full_generate_sec,
                        "retry_first_token_sec": retry_first_token_sec,
                        "retry_full_generate_sec": retry_full_generate_sec,
                    }
                )
                if isinstance(initial_full_generate_sec, (int, float)) and isinstance(
                    retry_full_generate_sec, (int, float)
                ):
                    answer_generation_timing["full_generate_sec"] = (
                        float(initial_full_generate_sec) + float(retry_full_generate_sec)
                    )
                if isinstance(initial_full_generate_sec, (int, float)) and isinstance(
                    retry_first_token_sec, (int, float)
                ):
                    answer_generation_timing["first_token_sec"] = (
                        float(initial_full_generate_sec) + float(retry_first_token_sec)
                    )
                else:
                    answer_generation_timing["first_token_sec"] = None
                raw_output_for_record = retry_raw_output
                output = retry_output
                if not output:
                    raise RuntimeError(
                        f"Qwen native-chat empty-answer retry also returned empty for "
                        f"{dataset_id} turn={turn.get('turn')}"
                    )
            else:
                answer_generation_timing.setdefault(
                    "empty_answer_retry_mode", args.empty_answer_retry
                )
                answer_generation_timing.setdefault("empty_answer_retry_used", False)
            inference_response_sec = time.time() - started
            answer_first_token_sec = answer_generation_timing.get("first_token_sec")
            answer_full_generate_sec = answer_generation_timing.get("full_generate_sec")
            (
                answer_input_text_tokens,
                answer_input_memory_tokens,
                answer_input_total_context_tokens,
            ) = answer_input_token_counts(answer_generation_timing)
            if isinstance(answer_full_generate_sec, (int, float)):
                inference_before_answer_sec = max(
                    0.0,
                    inference_response_sec - context_management_sec - float(answer_full_generate_sec),
                )
            else:
                inference_before_answer_sec = None
            if isinstance(answer_first_token_sec, (int, float)) and inference_before_answer_sec is not None:
                first_token_response_sec = (
                    context_management_sec
                    + inference_before_answer_sec
                    + float(answer_first_token_sec)
                )
            else:
                first_token_response_sec = None

            context_answer = None
            if args.dialogue_context_mode == "self":
                context_answer = output
            elif args.dialogue_context_mode == "gt":
                context_answer = reference
            if context_answer is not None:
                direct_dialogue_history.append({"question": question, "answer": str(context_answer or "")})

            rounded_answer_generation_timing = {
                key: (
                    round(float(value), 3)
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                    else value
                )
                for key, value in answer_generation_timing.items()
            }

            turn_results.append(
                {
                    "turn": turn.get("turn"),
                    "segment_start": segment_start,
                    "segment_end": segment_end,
                    "sample_start": sample_start,
                    # Evidence is sampled after the question arrives; see evaluation/scoring/streammt_eval/timing.py.
                    "evidence_prepared_after_question": True,
                    "sample_end": sample_end,
                    "sampled_timestamps": sampled_timestamps,
                    "sampled_frame_indices": sampled_frame_indices,
                    "sampled_windows": sampled_windows,
                    "answer_sample_indices": answer_sample_indices,
                    "answer_sampled_timestamps": answer_timestamps,
                    "answer_sampled_frame_indices": answer_frame_indices,
                    "answer_sampled_windows": answer_windows,
                    "answer_audio_windows": answer_audio_windows,
                    "question": question,
                    "generation_question": generation_question if generation_question != question else None,
                    "reference_answer": reference,
                    "prediction": output,
                    "raw_prediction": raw_output_for_record if raw_output_for_record != output else None,
                    "prediction_cleaned": raw_output_for_record != output,
                    "text_memory_retrieval": {},
                    "audio_transcript": audio_context.get("text", ""),
                    "audio_segments": audio_context.get("segments", []),
                    "aligned_transcript_snippets": aligned_transcript_snippets,
                    "aligned_transcript_window_mode": audio_context.get("aligned_window_mode"),
                    "audio_context_mode": "prompt" if transcript else "none",
                    "short_memory_subtitle_mode": "none",
                    "short_memory_subtitle_in_prompt": False,
                    "audio_memory_saved": False,
                    "audio_long_memory_chunks": [],
                    "audio_short_memory_chunks": [],
                    "audio_reused_from_previous_segment": bool(reuse_existing_segment),
                    "audio_asr_segment_start": audio_context.get("start"),
                    "audio_asr_segment_end": audio_context.get("end"),
                    "audio_turn_segment_start": segment_start,
                    "audio_turn_segment_end": segment_end,
                    "dialogue_context_mode": args.dialogue_context_mode,
                    "dialogue_context_manager": args.dialogue_context_manager,
                    "dialogue_history_turns": len(direct_dialogue_history) - (1 if context_answer is not None else 0),
                    "dialogue_context_raw_chars": len(direct_dialogue_history_text),
                    "dialogue_context_managed_chars": len(managed_dialogue_context),
                    "dialogue_context_injected_chars": len(injected_dialogue_context),
                    "dialogue_context_injected_budget_chars": max(
                        0, int(args.dialogue_context_manager_max_chars)
                    ),
                    "dialogue_context_manager_debug": dialogue_context_manager_debug,
                    "dialogue_context_saved_to_text_memory": False,
                    "video_processing_sec": round(evidence_prepare_sec, 3),
                    "memory_update_sec": 0.0,
                    "pre_question_compute_sec": round(evidence_prepare_sec, 3),
                    "stream_interval_sec": 0.0,
                    "stream_hidden_precompute_sec": 0.0,
                    "stream_residual_precompute_sec": round(evidence_prepare_sec, 3),
                    "stream_residual_parallel_memory_update_sec": round(evidence_prepare_sec, 3),
                    "online_rpd_background_wait_sec": round(max(evidence_prepare_sec, context_management_sec), 3),
                    "context_management_sec": round(context_management_sec, 3),
                    "inference_response_sec": round(inference_response_sec, 3),
                    "inference_before_answer_sec": (
                        round(inference_before_answer_sec, 3)
                        if isinstance(inference_before_answer_sec, (int, float))
                        else None
                    ),
                    "answer_generation_sec": (
                        round(float(answer_full_generate_sec), 3)
                        if isinstance(answer_full_generate_sec, (int, float))
                        else None
                    ),
                    "answer_full_generate_sec": (
                        round(float(answer_full_generate_sec), 3)
                        if isinstance(answer_full_generate_sec, (int, float))
                        else None
                    ),
                    "generation_sec": (
                        round(float(answer_full_generate_sec), 3)
                        if isinstance(answer_full_generate_sec, (int, float))
                        else None
                    ),
                    "answer_first_token_sec": (
                        round(float(answer_first_token_sec), 3)
                        if isinstance(answer_first_token_sec, (int, float))
                        else None
                    ),
                    "answer_input_text_tokens": answer_input_text_tokens,
                    "answer_input_memory_tokens": answer_input_memory_tokens,
                    "answer_input_total_context_tokens": answer_input_total_context_tokens,
                    "answer_generation_timing": rounded_answer_generation_timing,
                    "online_rpd_first_token_sec": (
                        round(first_token_response_sec, 3)
                        if isinstance(first_token_response_sec, (int, float))
                        else None
                    ),
                    "serial_first_token_rpd_sec": (
                        round(first_token_response_sec, 3)
                        if isinstance(first_token_response_sec, (int, float))
                        else None
                    ),
                    "online_response_parallel_sec": round(inference_response_sec, 3),
                    "online_response_sec": round(inference_response_sec, 3),
                    "elapsed_sec": round(inference_response_sec, 3),
                    "used_original_streamchat_logic": False,
                    "baseline_policy": "equal_sample",
                    "equal_sample_mode": args.equal_sample_mode,
                    "equal_sample_transcript_mode": str(
                        getattr(args, "equal_sample_transcript_mode", "auto") or "auto"
                    ),
                    "equal_sample_scope": args.equal_sample_scope,
                    "equal_sample_answer_frames": int(args.equal_sample_answer_frames or 0),
                }
            )
            torch.cuda.empty_cache()
    finally:
        cap.release()

    return {
        "dataset_id": row.get("id"),
        "video_id": row.get("video_id"),
        "video_path": str(video_path),
        "run_timestamp": row.get("run_timestamp"),
        "selection_modes": row.get("selection_modes"),
        "best_iteration": row.get("best_iteration"),
        "reward": row.get("reward"),
        "combined_score": row.get("combined_score"),
        "num_turns": len(turn_results),
        "streaming_policy": f"equal_sample_{args.equal_sample_mode}_{args.equal_sample_scope}",
        "turns": turn_results,
    }

def summarize(results: List[Dict[str, Any]], skipped: List[Dict[str, Any]]) -> Dict[str, Any]:
    elapsed = [
        turn.get("elapsed_sec")
        for result in results
        for turn in result.get("turns", [])
        if isinstance(turn.get("elapsed_sec"), (int, float))
    ]
    online_response = [
        turn.get("online_response_sec")
        for result in results
        for turn in result.get("turns", [])
        if isinstance(turn.get("online_response_sec"), (int, float))
    ]
    inference_response = [
        turn.get("inference_response_sec")
        for result in results
        for turn in result.get("turns", [])
        if isinstance(turn.get("inference_response_sec"), (int, float))
    ]
    online_rpd_first_token = [
        turn.get("online_rpd_first_token_sec")
        for result in results
        for turn in result.get("turns", [])
        if isinstance(turn.get("online_rpd_first_token_sec"), (int, float))
    ]
    online_parallel = [
        turn.get("online_response_parallel_sec")
        for result in results
        for turn in result.get("turns", [])
        if isinstance(turn.get("online_response_parallel_sec"), (int, float))
    ]
    stream_residual_parallel = [
        turn.get("stream_residual_parallel_memory_update_sec")
        for result in results
        for turn in result.get("turns", [])
        if isinstance(turn.get("stream_residual_parallel_memory_update_sec"), (int, float))
    ]
    answer_first_token = [
        turn.get("answer_first_token_sec")
        for result in results
        for turn in result.get("turns", [])
        if isinstance(turn.get("answer_first_token_sec"), (int, float))
    ]
    policies = sorted({str(r.get("streaming_policy")) for r in results if r.get("streaming_policy")})
    return {
        "num_completed_dialogues": len(results),
        "num_completed_turns": sum(len(r.get("turns", [])) for r in results),
        "num_skipped": len(skipped),
        "avg_generation_sec_per_turn": round(sum(elapsed) / len(elapsed), 3) if elapsed else None,
        "avg_offline_turn_wall_sec": round(sum(elapsed) / len(elapsed), 3) if elapsed else None,
        "avg_online_response_sec": round(sum(online_response) / len(online_response), 3) if online_response else None,
        "avg_inference_response_sec": round(sum(inference_response) / len(inference_response), 3) if inference_response else None,
        "avg_stream_residual_parallel_memory_update_sec": (
            round(sum(stream_residual_parallel) / len(stream_residual_parallel), 3)
            if stream_residual_parallel
            else None
        ),
        "avg_answer_first_token_sec": (
            round(sum(answer_first_token) / len(answer_first_token), 3)
            if answer_first_token
            else None
        ),
        "avg_online_rpd_first_token_sec": (
            round(sum(online_rpd_first_token) / len(online_rpd_first_token), 3)
            if online_rpd_first_token
            else None
        ),
        "avg_online_response_parallel_sec": (
            round(sum(online_parallel) / len(online_parallel), 3)
            if online_parallel
            else None
        ),
        "streaming_policy": policies[0] if len(policies) == 1 else "original_streamchat_segment_memory",
    }


def seed_dialogue(args: argparse.Namespace, row: Dict[str, Any]) -> int:
    """Seed python, numpy and torch for one dialogue (stable across shards and run order)."""
    import hashlib
    import random

    import numpy as np

    dialogue_id = str(row.get("id") or row.get("video_id") or "")
    digest = int(hashlib.sha256(dialogue_id.encode("utf-8")).hexdigest()[:8], 16)
    seed = (int(getattr(args, "seed", 42)) + digest) % (2**31 - 1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return seed


def main() -> None:
    args = parse_args()
    if args.short_memory_subtitle_mode != "none" and not args.enable_audio_asr:
        raise ValueError("--short-memory-subtitle-mode prompt requires --enable-audio-asr")
    if args.equal_sample_mode == "omni" and args.inference_policy != "equal_sample":
        raise ValueError("--equal-sample-mode omni is only valid with --inference-policy equal_sample")
    if args.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    configure_hf_cache(args.cache_dir, args.hf_local_files_only)
    paths = run_paths(args.output_root, args.run_name)

    rows = load_dataset(args)
    video_map = normalize_video_map(args.video_map, args.video_root)
    video_index = build_video_index(args.video_root)
    done = completed_ids(paths["predictions_jsonl"]) if args.resume else set()
    skipped: List[Dict[str, Any]] = []
    if args.resume and paths["skipped_json"].exists():
        loaded_skipped = json.loads(paths["skipped_json"].read_text(encoding="utf-8"))
        if isinstance(loaded_skipped, list):
            skipped = [item for item in loaded_skipped if isinstance(item, dict)]
    skipped_ids = {
        str(item.get("dataset_id"))
        for item in skipped
        if item.get("dataset_id") is not None
    }

    config = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "streamchat_root": str(STREAMCHAT_ROOT),
        "num_rows": len(rows),
        "cache_env": {
            "HF_HOME": os.environ.get("HF_HOME"),
            "HF_HUB_CACHE": os.environ.get("HF_HUB_CACHE"),
            "TRANSFORMERS_CACHE": os.environ.get("TRANSFORMERS_CACHE"),
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
        },
        "streaming_policy": (
            "original_streamchat_segment_memory"
            if args.inference_policy == "streamchat"
            else f"equal_sample_{args.equal_sample_mode}_{args.equal_sample_scope}"
        ),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    write_json(paths["config_json"], config)

    pending: List[Tuple[Dict[str, Any], Path]] = []
    for row in rows:
        dataset_id = str(row.get("id") or "")
        if dataset_id in done or dataset_id in skipped_ids:
            continue
        video_id = str(row.get("video_id") or "")
        video_path = resolve_video_path(video_id, video_map, video_index, args.video_root)
        if video_path is None:
            skipped.append({"dataset_id": row.get("id"), "video_id": video_id, "reason": "video_not_found"})
            continue
        pending.append((row, video_path))

    write_json(paths["skipped_json"], skipped)
    if args.dry_run:
        write_json(
            paths["summary_json"],
            {
                "dry_run": True,
                "num_resolved": len(pending),
                "num_skipped": len(skipped),
                "streaming_policy": config["streaming_policy"],
            },
        )
        print(f"[dry-run] resolved={len(pending)} skipped={len(skipped)} output_dir={paths['run_dir']}")
        return

    results: List[Dict[str, Any]] = []
    if args.resume and paths["predictions_jsonl"].exists():
        with paths["predictions_jsonl"].open("r", encoding="utf-8") as f:
            results = [json.loads(line) for line in f if line.strip()]

    models = load_models(args)
    asr_model = None
    need_asr = args.enable_audio_asr or (
        args.inference_policy == "equal_sample" and args.equal_sample_mode == "vision_transcript"
    )
    if need_asr:
        streaming_bucket_asr = (
            args.inference_policy == "streamchat"
            and bool(args.asr_per_time_bucket)
            and args.memory_leaf_mode == "asr_segment"
        )
        if streaming_bucket_asr:
            print(
                "[ASR] asr_segment + --asr-per-time-bucket (default): load live model; "
                "each dialogue segment is transcribed as --memory-leaf-time-chunks ffmpeg clips "
                "(no full-video precomputed slice for that path)."
            )
            asr_model = load_asr_model(args)
        else:
            missing_precomputed = [
                video_path for _, video_path in pending if find_precomputed_asr_path(video_path, args) is None
            ]
            if missing_precomputed:
                print(f"[ASR] live Whisper needed for {len(missing_precomputed)} video(s) without precomputed transcript.")
                asr_model = load_asr_model(args)
            else:
                print("[ASR] using precomputed Whisper transcripts for all pending videos.")
    replay_fn = replay_dialogue if args.inference_policy == "streamchat" else replay_equal_sample_dialogue
    desc = "Original StreamChat replay" if args.inference_policy == "streamchat" else "Equal-sample baseline"
    for row, video_path in tqdm(pending, desc=desc):
        try:
            seed_dialogue(args, row)
            result = replay_fn(row, video_path, models, args, paths, asr_model)
        except Exception as exc:
            tb = traceback.format_exc()
            print(tb)
            error_text = f"{type(exc).__name__}: {exc}".lower()
            fatal_cuda = "device-side assert" in error_text or "cudaerrorassert" in error_text
            try:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass
            skipped.append(
                {
                    "dataset_id": row.get("id"),
                    "video_id": row.get("video_id"),
                    "video_path": str(video_path),
                    "reason": f"inference_failed: {exc}",
                    "traceback": tb,
                }
            )
            write_json(paths["skipped_json"], skipped)
            write_json(paths["summary_json"], summarize(results, skipped))
            if fatal_cuda:
                raise RuntimeError(
                    "fatal CUDA error poisoned the worker context; restart the worker"
                ) from exc
            continue
        append_jsonl(paths["predictions_jsonl"], result)
        results.append(result)
        write_json(paths["predictions_json"], results)
        write_json(paths["summary_json"], summarize(results, skipped))

    write_json(paths["predictions_json"], results)
    write_json(paths["skipped_json"], skipped)
    write_json(paths["summary_json"], summarize(results, skipped))
    print(f"[OK] output_dir: {paths['run_dir']}")


if __name__ == "__main__":
    main()
