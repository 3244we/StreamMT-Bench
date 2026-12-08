#!/usr/bin/env python3
"""Run VST-7B on the timestamp-safe multi-turn dialogue dataset.

This adapter keeps the output schema close to the StreamChat uniform baseline:
one JSONL row per dialogue, with a ``turns`` list containing ``prediction``.
It uses the visible video prefix [0, turn_timestamp], strictly causal ASR, and
either predicted or GT dialogue history according to ``--history-mode``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2


PACKAGE_ROOT = Path(os.environ.get("STREAMMT_PACKAGE_ROOT", Path(__file__).resolve().parents[3]))
DEFAULT_DATASET = PACKAGE_ROOT / "data" / "streammt_bench.json"
DEFAULT_VIDEO_ROOT = PACKAGE_ROOT / "videos"
DEFAULT_VIDEO_MAP = PACKAGE_ROOT / "work" / "video_map.json"
DEFAULT_MODEL_PATH = "Catalan258/VST-7B"
DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "work" / "eval" / "predictions"
DEFAULT_PRECOMPUTED_ASR_DIR = PACKAGE_ROOT / "work" / "asr"
# livecc_utils from the upstream VST repository (VST-SFT/streaming_vlm/livecc_utils/src).
VST_LIVECC_SRC = Path(os.environ.get(
    "VST_LIVECC_SRC",
    PACKAGE_ROOT / "evaluation" / "third_party" / "VST" / "VST-SFT" / "streaming_vlm" / "livecc_utils" / "src",
))
VIDEO_EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch multi-turn VST inference.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--video-map", type=Path, default=DEFAULT_VIDEO_MAP)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--id", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--build-video-index", action="store_true")
    parser.add_argument("--disable-flash-attn", action="store_true")
    parser.add_argument("--hf-local-files-only", action="store_true", default=True)
    parser.add_argument("--no-hf-local-files-only", dest="hf_local_files_only", action="store_false")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-num-frames", type=int, default=120)
    parser.add_argument("--max-stream-vid-tokens", type=int, default=4096)
    parser.add_argument("--precomputed-asr-dir", type=Path, default=DEFAULT_PRECOMPUTED_ASR_DIR)
    parser.add_argument("--total-evidence-token-budget", type=int, default=4096)
    parser.add_argument("--asr-max-context-tokens", type=int, default=384)
    parser.add_argument("--history-mode", choices=("gt", "pred"), default="gt")
    parser.add_argument("--dialogue-context-manager", choices=("none", "selective"), default="none")
    parser.add_argument("--dialogue-context-manager-max-new-tokens", type=int, default=512)
    parser.add_argument("--dialogue-context-manager-max-chars", type=int, default=1200)
    parser.add_argument("--min-pixels", type=int, default=100 * 28 * 28)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.expanduser().open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def normalize_video_map(path: Optional[Path], video_root: Optional[Path]) -> Dict[str, Path]:
    if path is None:
        return {}
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise ValueError(f"--video-map must point to a JSON object: {path}")
    base = video_root.expanduser().resolve() if video_root else path.parent.resolve()
    out: Dict[str, Path] = {}
    for key, value in raw.items():
        candidate = Path(str(value)).expanduser()
        out[str(key)] = candidate if candidate.is_absolute() else base / candidate
    return out


def iter_video_files(root: Path) -> Iterable[Path]:
    for dirpath, _, filenames in os.walk(root):
        for filename in filenames:
            path = Path(dirpath) / filename
            if path.suffix.lower() in VIDEO_EXTENSIONS:
                yield path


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
    indexed = video_index.get(video_id)
    return indexed.resolve() if indexed and indexed.exists() else None


def load_dataset(args: argparse.Namespace) -> List[Dict[str, Any]]:
    rows = load_json(args.dataset)
    if not isinstance(rows, list):
        raise ValueError(f"Dataset must be a list: {args.dataset}")
    wanted = set(args.id or [])
    selected = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if wanted and row.get("id") not in wanted and row.get("video_id") not in wanted:
            continue
        dialogue = row.get("dialogue")
        if isinstance(dialogue, list) and dialogue:
            selected.append(row)
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must be in [0, num-shards)")
    selected = selected[args.shard_index :: args.num_shards]
    if args.start:
        selected = selected[args.start :]
    if args.limit is not None:
        selected = selected[: args.limit]
    return selected


def run_paths(output_root: Path, run_name: str) -> Dict[str, Path]:
    run_dir = output_root.expanduser().resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return {
        "run_dir": run_dir,
        "predictions_jsonl": run_dir / "predictions.jsonl",
        "predictions_json": run_dir / "predictions.json",
        "skipped_json": run_dir / "skipped.json",
        "summary_json": run_dir / "summary.json",
        "config_json": run_dir / "run_config.json",
    }


def completed_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            sid = str(row.get("dataset_id") or row.get("id") or "")
            if sid:
                done.add(sid)
    return done


def has_complete_first_token_timing(row: Dict[str, Any]) -> bool:
    turns = row.get("turns")
    if not isinstance(turns, list) or not turns:
        return False
    for turn in turns:
        if not isinstance(turn, dict):
            return False
        if not isinstance(turn.get("answer_first_token_sec"), (int, float)):
            return False
        timing = turn.get("answer_generation_timing")
        if not isinstance(timing, dict):
            return False
        if not isinstance(timing.get("first_token_sec"), (int, float)):
            return False
        if not isinstance(timing.get("full_generate_sec"), (int, float)):
            return False
    return True


def completed_ids_with_first_token_timing(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done

    complete_rows: List[Dict[str, Any]] = []
    dropped_rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sid = str(row.get("dataset_id") or row.get("id") or "")
            if sid and has_complete_first_token_timing(row):
                done.add(sid)
                complete_rows.append(row)
            else:
                dropped_rows.append({"line": line_no, "dataset_id": sid})

    if dropped_rows:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = path.with_name(f"{path.name}.before_first_token_resume_{stamp}.bak")
        path.replace(backup)
        with path.open("w", encoding="utf-8") as handle:
            for row in complete_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"[resume] removed {len(dropped_rows)} incomplete rows without first-token timing; "
            f"backup={backup}"
        )
    return done


def summarize(results: List[Dict[str, Any]], skipped: List[Dict[str, Any]]) -> Dict[str, Any]:
    elapsed = [
        turn.get("elapsed_sec")
        for result in results
        for turn in result.get("turns", [])
        if isinstance(turn.get("elapsed_sec"), (int, float))
    ]
    infer = [
        turn.get("inference_response_sec")
        for result in results
        for turn in result.get("turns", [])
        if isinstance(turn.get("inference_response_sec"), (int, float))
    ]
    return {
        "num_completed_dialogues": len(results),
        "num_completed_turns": sum(len(r.get("turns", [])) for r in results),
        "num_skipped": len(skipped),
        "avg_generation_sec_per_turn": round(sum(elapsed) / len(elapsed), 3) if elapsed else None,
        "avg_inference_response_sec": round(sum(infer) / len(infer), 3) if infer else None,
        "streaming_policies": sorted({str(r.get("streaming_policy")) for r in results if r.get("streaming_policy")}),
        "updated_at": datetime.now().isoformat(),
    }


def coerce_time(value: Any) -> Optional[float]:
    try:
        timestamp = float(value)
    except (TypeError, ValueError):
        return None
    return timestamp if timestamp >= 0 else None


def find_precomputed_asr_path(video_path: Path, video_id: str, asr_dir: Optional[Path]) -> Optional[Path]:
    if asr_dir is None:
        return None
    root = asr_dir.expanduser().resolve()
    if not root.exists():
        return None
    names = [video_path.stem, video_path.name, str(video_id or "").strip()]
    candidates: List[Path] = []
    seen: set[str] = set()
    for name in names:
        if not name or name in seen:
            continue
        seen.add(name)
        candidates.append(root / f"{name}_transcription.json")
    return next((path for path in candidates if path.exists()), None)


def visible_asr_context(
    *,
    video_path: Path,
    video_id: str,
    current_time: float,
    asr_dir: Optional[Path],
    tokenizer: Any,
    max_tokens: int,
) -> Tuple[str, Dict[str, Any]]:
    """Build a causal [0, t] transcript and retain its most recent tokens.

    A segment is visible only after its end timestamp, preventing text from a
    Whisper segment that crosses the question time from leaking future speech.
    """
    transcript_path = find_precomputed_asr_path(video_path, video_id, asr_dir)
    debug: Dict[str, Any] = {
        "available": transcript_path is not None,
        "source_path": str(transcript_path) if transcript_path else None,
        "visible_end_sec": float(current_time),
        "segment_policy": "segment_end_le_question_timestamp",
        "max_context_tokens": int(max_tokens),
        "visible_segments": 0,
        "raw_tokens": 0,
        "used_tokens": 0,
        "truncated": False,
    }
    if transcript_path is None:
        return "", debug
    try:
        raw = load_json(transcript_path)
    except Exception as exc:
        debug.update({"available": False, "load_error": f"{type(exc).__name__}: {exc}"})
        return "", debug
    segments = raw.get("segments") if isinstance(raw, dict) else None
    if not isinstance(segments, list):
        debug.update({"available": False, "load_error": "segments_not_list"})
        return "", debug
    selected: List[Dict[str, Any]] = []
    texts: List[str] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        start = coerce_time(segment.get("start"))
        end = coerce_time(segment.get("end"))
        text = " ".join(str(segment.get("text") or "").split())
        if start is None or end is None or not text:
            continue
        if start < 0.0 or end > float(current_time) + 1e-6:
            continue
        selected.append({"start": start, "end": end, "text": text})
        texts.append(text)
    transcript = " ".join(texts).strip()
    token_ids = tokenizer.encode(transcript, add_special_tokens=False) if transcript else []
    raw_count = len(token_ids)
    if max_tokens > 0 and raw_count > max_tokens:
        token_ids = token_ids[-max_tokens:]
        transcript = tokenizer.decode(token_ids, skip_special_tokens=True).strip()
    used_ids = tokenizer.encode(transcript, add_special_tokens=False) if transcript else []
    debug.update(
        {
            "available": bool(selected),
            "language": raw.get("language") if isinstance(raw, dict) else None,
            "visible_segments": len(selected),
            "first_visible_start_sec": selected[0]["start"] if selected else None,
            "last_visible_end_sec": selected[-1]["end"] if selected else None,
            "raw_tokens": raw_count,
            "used_tokens": len(used_ids),
            "truncated": raw_count > len(used_ids),
            "used_chars": len(transcript),
        }
    )
    return transcript, debug


def video_metadata(
    video_path: Path,
) -> Tuple[Optional[float], Optional[int], Optional[float], Optional[int], Optional[int]]:
    capture = cv2.VideoCapture(str(video_path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        capture.release()
    duration = frame_count / fps if fps and frame_count else None
    return (fps or None), (frame_count or None), duration, (width or None), (height or None)


def floor_by_factor(value: int, factor: int) -> int:
    return (value // factor) * factor


def window_sampling(
    video_path: Path,
    current_time: float,
    max_num_frames: int,
    visual_token_budget: int,
    min_pixels: int,
    frame_factor: int = 2,
) -> Dict[str, Any]:
    from qwen_vl_utils.vision_process import smart_resize

    fps, frame_count, duration, width, height = video_metadata(video_path)
    tokens_per_frame_pair: Optional[int] = None
    frame_budget_from_visual_tokens = int(max_num_frames)
    if width and height:
        # qwen-vl-utils enforces at least min_pixels on every frame and merges
        # FRAME_FACTOR=2 adjacent frames into one temporal token group.  Thus a
        # per-video pixel cap cannot reduce a 120-frame input below ~5.5k
        # tokens.  Compute the quantized spatial tokens for this aspect ratio
        # and control the number of sampled frames instead.
        resized_height, resized_width = smart_resize(
            int(height),
            int(width),
            factor=28,
            min_pixels=int(min_pixels),
            max_pixels=int(min_pixels * 1.05),
        )
        tokens_per_frame_pair = max(1, int(resized_height * resized_width // (28 * 28)))
        temporal_groups = max(1, int(visual_token_budget) // tokens_per_frame_pair)
        frame_budget_from_visual_tokens = max(
            frame_factor,
            floor_by_factor(min(int(max_num_frames), temporal_groups * frame_factor), frame_factor),
        )
    effective_end = current_time
    if duration is not None:
        effective_end = min(effective_end, duration)
    if fps and effective_end > 0:
        total_window_frames = int(max(0, effective_end) * fps)
        if frame_count is not None:
            total_window_frames = min(total_window_frames, frame_count)
        nframes = floor_by_factor(
            min(frame_budget_from_visual_tokens, max(total_window_frames, frame_factor)),
            frame_factor,
        )
    else:
        total_window_frames = None
        nframes = floor_by_factor(frame_budget_from_visual_tokens, frame_factor)
    nframes = max(frame_factor, nframes)
    return {
        "video_start": 0.0,
        "video_end": effective_end,
        "nframes": nframes,
        "source_fps": fps,
        "source_frame_count": frame_count,
        "source_duration": duration,
        "source_width": width,
        "source_height": height,
        "total_window_frames_est": total_window_frames,
        "visual_tokens_per_frame_pair_est": tokens_per_frame_pair,
        "frame_budget_from_visual_tokens": frame_budget_from_visual_tokens,
        "estimated_visual_tokens": (
            int(nframes // frame_factor * tokens_per_frame_pair)
            if tokens_per_frame_pair is not None
            else None
        ),
    }


def setup_vst_imports(max_stream_vid_tokens: int, max_num_frames: int, min_pixels: int) -> Any:
    total_pixels = int(max_stream_vid_tokens * 28 * 28)
    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord+")
    os.environ.setdefault("VIDEO_TOTAL_PIXELS", str(total_pixels))
    os.environ.setdefault("VIDEO_MAX_PIXELS", str(total_pixels))
    os.environ.setdefault("VIDEO_MIN_PIXELS", str(int(min_pixels)))
    os.environ.setdefault("FPS_MAX_FRAMES", str(int(max_num_frames)))
    if str(VST_LIVECC_SRC) not in sys.path:
        sys.path.insert(0, str(VST_LIVECC_SRC))

    import qwen_vl_utils.vision_process as vision_process

    if not hasattr(vision_process, "IMAGE_FACTOR"):
        # Older VST livecc_utils expects this module-level constant from older
        # qwen-vl-utils. In current qwen-vl-utils it is computed as
        # image_patch_size * SPATIAL_MERGE_SIZE, i.e. 14 * 2 for Qwen2.5-VL.
        vision_process.IMAGE_FACTOR = 28
    if not hasattr(vision_process, "VIDEO_TOTAL_PIXELS"):
        vision_process.VIDEO_TOTAL_PIXELS = total_pixels
    if not hasattr(vision_process, "VIDEO_MAX_PIXELS"):
        vision_process.VIDEO_MAX_PIXELS = total_pixels
    vision_process.VIDEO_MIN_PIXELS = int(os.environ["VIDEO_MIN_PIXELS"])
    vision_process.FPS_MAX_FRAMES = int(os.environ["FPS_MAX_FRAMES"])

    import livecc_utils  # noqa: F401
    from livecc_utils.video_process_patch import _read_video_decord_plus
    from qwen_vl_utils import process_vision_info

    def _read_video_decord_plus_current_api(ele: Dict[str, Any]) -> Tuple[Any, Dict[str, Any], float]:
        video, sample_fps = _read_video_decord_plus(ele)
        metadata = {
            "fps": sample_fps,
            "frames_indices": None,
            "total_num_frames": int(video.shape[0]) if hasattr(video, "shape") else None,
            "video_backend": "decord+",
        }
        return video, metadata, sample_fps

    vision_process.VIDEO_READER_BACKENDS["decord+"] = _read_video_decord_plus_current_api
    return process_vision_info


def load_model(args: argparse.Namespace):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        str(args.model_path),
        trust_remote_code=True,
        local_files_only=args.hf_local_files_only,
    )
    model_kwargs: Dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
        "local_files_only": args.hf_local_files_only,
    }
    if not args.disable_flash_attn:
        model_kwargs["attn_implementation"] = "flash_attention_2"
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(args.model_path), **model_kwargs).to(args.device)
    except ImportError as exc:
        if model_kwargs.get("attn_implementation") == "flash_attention_2":
            print(f"[load_model] flash_attention_2 unavailable, retrying with default attention: {exc}", flush=True)
            model_kwargs.pop("attn_implementation", None)
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(args.model_path), **model_kwargs).to(args.device)
        else:
            raise
    model.eval()
    return model, processor


def build_messages(
    history: List[Tuple[str, str]],
    question: str,
    video_path: Path,
    sampling: Dict[str, Any],
    visual_token_budget: int,
    min_pixels: int,
    managed_dialogue_context: str = "",
    visible_asr: str = "",
    asr_visible_end_sec: Optional[float] = None,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    for prev_question, prev_answer in history:
        messages.append({"role": "user", "content": [{"type": "text", "text": prev_question}]})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": prev_answer}]})

    context_text = ""
    if managed_dialogue_context.strip():
        context_text = (
            "Relevant prior dialogue context selected by the context manager:\n"
            f"{managed_dialogue_context.strip()}\n\n"
        )
    asr_text = ""
    if visible_asr.strip():
        asr_text = (
            f"Visible speech transcript up to {float(asr_visible_end_sec or sampling['video_end']):.2f}s "
            "(recent causal context):\n"
            f"{visible_asr.strip()}\n\n"
        )
    prompt = (
        f"You are watching the video from 0.0s to {sampling['video_end']:.1f}s.\n"
        "Answer the question only using information observable up to the current timestamp.\n\n"
        f"{context_text}"
        f"{asr_text}"
        f"Question: {question.strip()}\n\n"
        "Respond in a concise natural sentence. Do not output only an option letter."
    )
    video_payload = {
        "type": "video",
        "video": str(video_path),
        "video_start": 0.0,
        "video_end": float(sampling["video_end"]),
        "nframes": int(sampling["nframes"]),
        "total_pixels": int(visual_token_budget * 28 * 28),
        "min_pixels": int(min_pixels),
    }
    messages.append({"role": "user", "content": [video_payload, {"type": "text", "text": prompt}]})
    return messages


def run_turn(
    model: Any,
    processor: Any,
    process_vision_info: Any,
    messages: List[Dict[str, Any]],
    device: str,
    max_new_tokens: int,
) -> Tuple[str, Dict[str, Any]]:
    import torch
    from transformers import TextIteratorStreamer

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    tokenizer = getattr(processor, "tokenizer", processor)
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
        timeout=600,
    )
    generation_timing: Dict[str, Any] = {
        "streaming_first_token_enabled": True,
        "max_new_tokens": float(max_new_tokens),
        "input_token_count": float(inputs["input_ids"].shape[1]) if "input_ids" in inputs else None,
    }
    if "input_ids" in inputs:
        video_token_id = tokenizer.convert_tokens_to_ids("<|video_pad|>")
        if isinstance(video_token_id, int) and video_token_id >= 0:
            visual_tokens = int((inputs["input_ids"] == video_token_id).sum().item())
            generation_timing["visual_input_tokens"] = float(visual_tokens)
            generation_timing["nonvisual_input_tokens"] = float(inputs["input_ids"].numel() - visual_tokens)
    started_at = time.time()
    errors: List[BaseException] = []

    def worker() -> None:
        try:
            with torch.inference_mode():
                model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, streamer=streamer)
        except BaseException as exc:
            errors.append(exc)
            try:
                streamer.on_finalized_text("", stream_end=True)
            except Exception:
                pass

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    chunks: List[str] = []
    saw_first = False
    for chunk in streamer:
        if chunk and not saw_first:
            generation_timing["first_token_sec"] = time.time() - started_at
            saw_first = True
        chunks.append(chunk)
    thread.join()
    generation_timing["full_generate_sec"] = time.time() - started_at
    if not saw_first:
        generation_timing["first_token_sec"] = None
    if errors:
        raise errors[0]
    return "".join(chunks).strip(), generation_timing


def strip_thinking_text(text: str) -> str:
    cleaned = str(text or "")
    while "<think>" in cleaned and "</think>" in cleaned:
        before, rest = cleaned.split("<think>", 1)
        _, after = rest.split("</think>", 1)
        cleaned = before + after
    return cleaned.strip()


def normalize_managed_dialogue_context(text: str, max_chars: int) -> str:
    cleaned = strip_thinking_text(text)
    lower = cleaned.lower()
    if "use_context: no" in lower:
        return ""
    marker = "relevant prior dialogue context:"
    idx = lower.find(marker)
    if idx >= 0:
        cleaned = cleaned[idx + len(marker) :].strip()
    if "use_context: yes" in cleaned.lower():
        cleaned = cleaned.replace("USE_CONTEXT: yes", "").replace("use_context: yes", "").strip()
    if max_chars > 0 and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
    return cleaned


def format_direct_dialogue_history(history: List[Tuple[str, str]]) -> str:
    chunks: List[str] = []
    for idx, (question, answer) in enumerate(history, start=1):
        q = str(question or "").strip()
        a = str(answer or "").strip()
        if q or a:
            chunks.append(f"Turn {idx}\nQ: {q}\nA: {a}")
    return "\n\n".join(chunks).strip()


def run_text_generation(
    model: Any,
    processor: Any,
    prompt: str,
    device: str,
    max_new_tokens: int,
) -> str:
    import torch

    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], padding=True, return_tensors="pt")
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    input_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
    generated_ids = output_ids[:, input_len:]
    tokenizer = getattr(processor, "tokenizer", processor)
    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()


def manage_dialogue_context_vst(
    *,
    model: Any,
    processor: Any,
    dialogue_history_text: str,
    question: str,
    device: str,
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
    raw = run_text_generation(
        model,
        processor,
        prompt,
        device,
        max_new_tokens=max(1, int(max_new_tokens)),
    )
    managed = normalize_managed_dialogue_context(raw, max_chars=max(0, int(max_chars)))
    return managed, {
        "enabled": True,
        "skipped": None,
        "dialogue_history_chars": len(history_text),
        "raw_output": strip_thinking_text(raw),
        "managed_context": managed,
        "managed_context_chars": len(managed),
        "max_new_tokens": max_new_tokens,
        "max_chars": max_chars,
    }


def run_dialogue(
    row: Dict[str, Any],
    video_path: Path,
    model: Any,
    processor: Any,
    process_vision_info: Any,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    history: List[Tuple[str, str]] = []
    turn_results: List[Dict[str, Any]] = []
    dialogue = row.get("dialogue") or []
    dialogue_start = time.time()

    for turn in dialogue:
        current_time = coerce_time(turn.get("timestamp"))
        if current_time is None:
            raise ValueError(f"invalid timestamp for dataset_id={row.get('id')} turn={turn.get('turn')}")
        question = str(turn.get("q") or "").strip()
        reference_answer = str(turn.get("a") or "").strip()
        asr_started = time.time()
        tokenizer = getattr(processor, "tokenizer", processor)
        visible_asr, asr_debug = visible_asr_context(
            video_path=video_path,
            video_id=str(row.get("video_id") or ""),
            current_time=current_time,
            asr_dir=args.precomputed_asr_dir,
            tokenizer=tokenizer,
            max_tokens=max(0, int(args.asr_max_context_tokens)),
        )
        asr_load_sec = time.time() - asr_started
        asr_used_tokens = int(asr_debug.get("used_tokens") or 0)
        visual_token_budget = max(
            1,
            min(
                int(args.max_stream_vid_tokens),
                int(args.total_evidence_token_budget) - asr_used_tokens,
            ),
        )
        sampling = window_sampling(
            video_path,
            current_time,
            args.max_num_frames,
            visual_token_budget,
            args.min_pixels,
        )
        active_history = list(history)
        direct_dialogue_history_text = format_direct_dialogue_history(active_history)
        use_ctxmgr = (
            args.history_mode in {"gt", "pred"}
            and args.dialogue_context_manager == "selective"
        )
        context_management_sec = 0.0
        managed_dialogue_context = ""
        dialogue_context_manager_debug: Optional[Dict[str, Any]] = None
        if use_ctxmgr and direct_dialogue_history_text:
            context_started = time.time()
            managed_dialogue_context, dialogue_context_manager_debug = manage_dialogue_context_vst(
                model=model,
                processor=processor,
                dialogue_history_text=direct_dialogue_history_text,
                question=question,
                device=args.device,
                max_new_tokens=args.dialogue_context_manager_max_new_tokens,
                max_chars=args.dialogue_context_manager_max_chars,
            )
            context_management_sec = time.time() - context_started
        elif use_ctxmgr:
            dialogue_context_manager_debug = {
                "enabled": True,
                "skipped": "empty_dialogue_history",
                "dialogue_history_chars": 0,
                "managed_context_chars": 0,
            }

        messages = build_messages(
            [] if use_ctxmgr else history,
            question,
            video_path,
            sampling,
            visual_token_budget,
            args.min_pixels,
            managed_dialogue_context=managed_dialogue_context,
            visible_asr=visible_asr,
            asr_visible_end_sec=current_time,
        )
        started = time.time()
        prediction, answer_generation_timing = run_turn(
            model,
            processor,
            process_vision_info,
            messages,
            args.device,
            args.max_new_tokens,
        )
        elapsed = time.time() - started
        inference_response_with_context_sec = asr_load_sec + context_management_sec + elapsed
        answer_first_token_sec = answer_generation_timing.get("first_token_sec")
        answer_full_generate_sec = answer_generation_timing.get("full_generate_sec")
        inference_before_answer_sec = (
            max(0.0, elapsed - float(answer_full_generate_sec))
            if isinstance(answer_full_generate_sec, (int, float))
            else None
        )
        online_rpd_background_wait_sec = asr_load_sec + context_management_sec
        first_token_response_sec = (
            online_rpd_background_wait_sec + inference_before_answer_sec + float(answer_first_token_sec)
            if isinstance(inference_before_answer_sec, (int, float))
            and isinstance(answer_first_token_sec, (int, float))
            else None
        )
        rounded_answer_generation_timing = {
            key: (
                round(float(value), 3)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else value
            )
            for key, value in answer_generation_timing.items()
        }
        actual_visual_input_tokens = answer_generation_timing.get("visual_input_tokens")
        actual_total_input_tokens = answer_generation_timing.get("input_token_count")
        actual_evidence_input_tokens = (
            int(actual_visual_input_tokens) + asr_used_tokens
            if isinstance(actual_visual_input_tokens, (int, float))
            else None
        )
        turn_results.append(
            {
                "turn": turn.get("turn"),
                "timestamp": current_time,
                "segment_start": 0.0,
                "segment_end": sampling["video_end"],
                "question": question,
                "reference_answer": reference_answer,
                "prediction": prediction,
                "raw_prediction": None,
                "prediction_cleaned": False,
                "dialogue_context_mode": args.history_mode,
                "dialogue_context_manager": args.dialogue_context_manager,
                "dialogue_context_manager_debug": dialogue_context_manager_debug,
                "dialogue_context_raw_chars": len(direct_dialogue_history_text),
                "dialogue_context_managed_chars": len(managed_dialogue_context),
                "visible_history_chars": sum(len(q) + len(a) for q, a in history),
                "visible_visual_frames": sampling["nframes"],
                "max_num_frames": args.max_num_frames,
                "frame_budget_from_visual_tokens": sampling["frame_budget_from_visual_tokens"],
                "visual_tokens_per_frame_pair_est": sampling["visual_tokens_per_frame_pair_est"],
                "estimated_visual_tokens": sampling["estimated_visual_tokens"],
                "max_stream_vid_tokens": args.max_stream_vid_tokens,
                "total_evidence_token_budget": args.total_evidence_token_budget,
                "visual_token_budget": visual_token_budget,
                "asr_max_context_tokens": args.asr_max_context_tokens,
                "asr_context_tokens": asr_used_tokens,
                "asr_available": bool(asr_debug.get("available")),
                "asr_context": visible_asr,
                "asr_debug": asr_debug,
                "asr_load_sec": round(asr_load_sec, 3),
                "evidence_budget_sum": visual_token_budget + asr_used_tokens,
                "actual_visual_input_tokens": (
                    int(actual_visual_input_tokens)
                    if isinstance(actual_visual_input_tokens, (int, float))
                    else None
                ),
                "actual_evidence_input_tokens": actual_evidence_input_tokens,
                "answer_input_total_context_tokens": (
                    int(actual_total_input_tokens)
                    if isinstance(actual_total_input_tokens, (int, float))
                    else None
                ),
                "answer_input_memory_tokens": actual_evidence_input_tokens,
                "source_fps": sampling["source_fps"],
                "source_frame_count": sampling["source_frame_count"],
                "source_duration": sampling["source_duration"],
                "source_width": sampling["source_width"],
                "source_height": sampling["source_height"],
                "video_processing_sec": 0.0,
                "memory_update_sec": 0.0,
                "pre_question_compute_sec": 0.0,
                "stream_interval_sec": 0.0,
                "stream_hidden_precompute_sec": 0.0,
                "stream_residual_precompute_sec": 0.0,
                "stream_residual_parallel_memory_update_sec": 0.0,
                "online_rpd_background_wait_sec": round(online_rpd_background_wait_sec, 3),
                "context_management_sec": round(context_management_sec, 3),
                "inference_response_sec": round(inference_response_with_context_sec, 3),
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
                "online_response_parallel_sec": round(inference_response_with_context_sec, 3),
                "online_response_sec": round(elapsed + context_management_sec + asr_load_sec, 3),
                "elapsed_sec": round(elapsed, 3),
            }
        )
        history_answer = reference_answer if args.history_mode == "gt" else prediction
        history.append((question, history_answer))

    return {
        "dataset_id": row.get("id"),
        "id": row.get("id"),
        "video_id": row.get("video_id"),
        "video_path": str(video_path),
        "run_timestamp": row.get("run_timestamp"),
        "session_id": row.get("session_id"),
        "source_file": row.get("source_file"),
        "root_entity": row.get("root_entity"),
        "selected_leaf_entity": row.get("selected_leaf_entity"),
        "num_turns": len(turn_results),
        "streaming_policy": "vst_visual_prefix_causal_asr_total_budget",
        "model_family": "vst7b_qwen2_5_vl",
        "audio_mode": "asr",
        "dialogue_context_mode": args.history_mode,
        "dialogue_context_manager": args.dialogue_context_manager,
        "max_new_tokens": args.max_new_tokens,
        "max_num_frames": args.max_num_frames,
        "max_stream_vid_tokens": args.max_stream_vid_tokens,
        "total_evidence_token_budget": args.total_evidence_token_budget,
        "asr_max_context_tokens": args.asr_max_context_tokens,
        "turns": turn_results,
        "dialogue_elapsed_sec": time.time() - dialogue_start,
    }


def main() -> None:
    args = parse_args()
    if args.total_evidence_token_budget <= 0:
        raise ValueError("--total-evidence-token-budget must be positive")
    if args.asr_max_context_tokens < 0:
        raise ValueError("--asr-max-context-tokens must be non-negative")
    if args.asr_max_context_tokens >= args.total_evidence_token_budget:
        raise ValueError("--asr-max-context-tokens must be smaller than the total evidence budget")
    if args.max_stream_vid_tokens < args.total_evidence_token_budget:
        raise ValueError(
            "--max-stream-vid-tokens must be at least the total evidence budget "
            "so no-ASR turns retain the full visual budget"
        )
    paths = run_paths(args.output_root, args.run_name)
    rows = load_dataset(args)
    video_map = normalize_video_map(args.video_map, args.video_root)
    video_index = build_video_index(args.video_root) if args.build_video_index else {}
    done = completed_ids_with_first_token_timing(paths["predictions_jsonl"]) if args.resume else set()
    skipped: List[Dict[str, Any]] = []
    pending: List[Tuple[Dict[str, Any], Path]] = []

    write_json(
        paths["config_json"],
        {
            "dataset": str(args.dataset),
            "video_root": str(args.video_root),
            "video_map": str(args.video_map),
            "model_path": str(args.model_path),
            "run_name": args.run_name,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "history_mode": args.history_mode,
            "max_new_tokens": args.max_new_tokens,
            "max_num_frames": args.max_num_frames,
            "max_stream_vid_tokens": args.max_stream_vid_tokens,
            "precomputed_asr_dir": str(args.precomputed_asr_dir),
            "total_evidence_token_budget": args.total_evidence_token_budget,
            "asr_max_context_tokens": args.asr_max_context_tokens,
            "budget_policy": "visual_budget=total_evidence_budget-actual_causal_asr_tokens",
            "hf_local_files_only": args.hf_local_files_only,
            "dry_run": args.dry_run,
            "created_at": datetime.now().isoformat(),
        },
    )

    for row in rows:
        dataset_id = str(row.get("id") or "")
        if dataset_id in done:
            continue
        video_id = str(row.get("video_id") or "")
        video_path = resolve_video_path(video_id, video_map, video_index, args.video_root)
        if video_path is None:
            skipped.append({"dataset_id": dataset_id, "video_id": video_id, "reason": "video_not_found"})
            continue
        pending.append((row, video_path))

    if args.dry_run:
        write_json(paths["skipped_json"], skipped)
        write_json(paths["summary_json"], {"num_pending": len(pending), "num_skipped": len(skipped)})
        print(f"[dry-run] pending={len(pending)} skipped={len(skipped)} output_dir={paths['run_dir']}")
        for row, video_path in pending[:5]:
            print(f"[dry-run] {row.get('id')} -> {video_path}")
        return

    if args.resume and paths["predictions_jsonl"].exists():
        results = []
        with paths["predictions_jsonl"].open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    results.append(json.loads(line))
    else:
        results = []

    process_vision_info = setup_vst_imports(args.max_stream_vid_tokens, args.max_num_frames, args.min_pixels)
    model, processor = load_model(args)

    for index, (row, video_path) in enumerate(pending, start=1):
        dataset_id = str(row.get("id") or "")
        print(f"[{index}/{len(pending)}] START dataset_id={dataset_id} video_id={row.get('video_id')}", flush=True)
        try:
            result = run_dialogue(row, video_path, model, processor, process_vision_info, args)
        except Exception as exc:  # keep a long batch alive and record exact failure
            skipped.append(
                {
                    "dataset_id": dataset_id,
                    "video_id": row.get("video_id"),
                    "reason": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            write_json(paths["skipped_json"], skipped)
            write_json(paths["summary_json"], summarize(results, skipped))
            print(f"[{index}/{len(pending)}] SKIP dataset_id={dataset_id}: {exc}", flush=True)
            continue
        append_jsonl(paths["predictions_jsonl"], result)
        results.append(result)
        write_json(paths["predictions_json"], results)
        write_json(paths["summary_json"], summarize(results, skipped))
        print(f"[{index}/{len(pending)}] DONE dataset_id={dataset_id}", flush=True)

    write_json(paths["predictions_json"], results)
    write_json(paths["skipped_json"], skipped)
    write_json(paths["summary_json"], summarize(results, skipped))
    print(f"DONE completed={len(results)} skipped={len(skipped)} output_dir={paths['run_dir']}", flush=True)


if __name__ == "__main__":
    main()
