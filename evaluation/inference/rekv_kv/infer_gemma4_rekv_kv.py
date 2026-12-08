#!/usr/bin/env python3
"""Gemma4 ReKV runner with the same hybrid-KV memory design as the Qwen3.5/3.8 runner.

Uses ``gemma4_rekv_kv_memory.Gemma4HybridKVMemory`` as the memory, in place of
the embedding-retrieval memory of rekv_fair/infer_gemma4_rekv.py. Video sampling,
audio clips, the dialogue-context manager and the output schema come from that
script, which is imported as a module.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
SUPPORT_DIR = Path(os.environ.get("STREAMMT_REKV_FAIR_DIR", SCRIPT_DIR.parent / "rekv_fair"))
sys.path[:0] = [str(SCRIPT_DIR), str(SUPPORT_DIR)]

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import logging as hf_logging  # noqa: E402

import infer_gemma4_rekv as base  # noqa: E402
import rekv_common  # noqa: E402
from gemma4_rekv_kv_memory import Gemma4HybridKVMemory  # noqa: E402

BACKEND = "gemma4_rekv_hybrid_kv_transformers"
MEMORY_MODE = "gemma4_hybrid_kv"


class Gemma4ReKVKVMemory(base.Gemma4ReKVMemory):
    """Frame/audio sampling from rekv_fair/infer_gemma4_rekv.py, hybrid-KV memory from gemma4_rekv_kv_memory."""

    def __init__(self, *, adapter: Any, processor: Any, model: Any, args: argparse.Namespace, audio_cache_dir: Path) -> None:
        super().__init__(adapter=adapter, processor=processor, model=model, args=args, audio_cache_dir=audio_cache_dir)
        self.kv = Gemma4HybridKVMemory(adapter=adapter, processor=processor, model=model, args=args, encode_audio=None)
        self.audio_limit: Optional[float] = None

    def _encode_audio_clipped(self, video_path: Path, timestamp: float, tag: str) -> Optional[torch.Tensor]:
        """Base _encode_audio_near, with the window cut at the current question time."""
        half = max(0.1, float(self.args.audio_window_sec) / 2.0)
        start = max(0.0, timestamp - half)
        end = timestamp + half if self.audio_limit is None else min(timestamp + half, self.audio_limit)
        if end - start < 0.1:
            return None
        audio_path = self._extract_audio_clip(video_path, start, end, tag)
        if audio_path is None:
            return None
        try:
            audio = self.adapter.encode_audio_file(audio_path, self.processor, self.model, str(base.model_device(self.model)))
        except Exception:
            self.audio_failures += 1
            return None
        if audio is None or audio.numel() == 0:
            return None
        return base.resize_token_span(audio, int(self.args.audio_tokens_per_block))

    def add_video_audio_blocks(self, video_path: Path, frames: Sequence[Image.Image], timestamps: Sequence[float], tag: str) -> int:
        if not frames:
            return 0
        visual_features = self.adapter.encode_frames(frames, self.processor, self.model, str(base.model_device(self.model)))
        visuals: List[torch.Tensor] = []
        audios: List[Optional[torch.Tensor]] = []
        for idx, (visual_raw, timestamp) in enumerate(zip(visual_features, timestamps)):
            visuals.append(base.resize_token_span(visual_raw, int(self.args.visual_block_tokens)))
            audios.append(self._encode_audio_clipped(video_path, float(timestamp), f"{tag}_block{idx:04d}"))
        added = self.kv.add_blocks(visuals, audios, [float(t) for t in timestamps])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return added

    def add_segment(self, video_path: Path, start_time: float, end_time: float) -> Dict[str, Any]:
        self.audio_limit = float(end_time)
        stats = super().add_segment(video_path, start_time, end_time)
        stats["total_memory_blocks"] = len(self.kv.blocks)
        return stats

    def generate(self, **kwargs: Any):
        return self.kv.generate(**kwargs)


def parse_args() -> argparse.Namespace:
    """The base parser plus two options, added before parsing.

    Going through the (possibly scheduler-patched) ``parse_args`` keeps profile
    values for the new options working the same way as for the base ones.
    """
    parse = argparse.ArgumentParser.parse_args

    def add_and_parse(parser: argparse.ArgumentParser, args: Any = None, namespace: Any = None) -> argparse.Namespace:
        parser.add_argument("--replay-local-tokens", type=int, default=15000)
        parser.add_argument("--replay-encode-batch-size", type=int, default=4)
        return parse(parser, args, namespace)

    argparse.ArgumentParser.parse_args = add_and_parse
    try:
        return base.parse_args()
    finally:
        argparse.ArgumentParser.parse_args = parse


def relabel(result: Dict[str, Any]) -> Dict[str, Any]:
    result["memory_mode"] = MEMORY_MODE
    result["rekv_version"] = rekv_common.REKV_VERSION
    for turn in result.get("turn_outputs", []):
        turn["memory_mode"] = MEMORY_MODE
    return result


def main() -> int:
    args = parse_args()
    os.environ.setdefault("REKV_GEMMA4_FRAME_BATCH", str(max(1, args.replay_encode_batch_size)))
    base.configure_cache(args.cache_dir)
    hf_logging.set_verbosity_error()
    base.Gemma4ReKVMemory = Gemma4ReKVKVMemory

    run_dir = base.build_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_jsonl = run_dir / "predictions.jsonl"
    expected_memory_tokens = int(args.retrieve_memory_blocks) * (
        int(args.visual_block_tokens) + int(args.audio_tokens_per_block) + 4
    )
    base.write_json(
        run_dir / "run_config.json",
        {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "backend": BACKEND,
            "rekv_version": rekv_common.REKV_VERSION,
            "fair_context_budget": {
                "memory_cap_target_tokens": 4096,
                "target_retrieve_blocks": int(args.retrieve_memory_blocks),
                "visual_block_tokens": int(args.visual_block_tokens),
                "audio_tokens_per_block": int(args.audio_tokens_per_block),
                "marker_tokens_per_block": 4,
                "expected_block_memory_tokens_when_full": expected_memory_tokens,
                "note": "init prompt tokens are added on top; see replay_cache.retrieved_memory_tokens",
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

    rows = base.load_json(args.dataset)
    video_map = base.load_video_map(args.video_map)
    completed = base.load_completed(predictions_jsonl) if args.resume else set()
    adapter = model = processor = None
    if not args.dry_run:
        adapter, _, model, processor = base.load_gemma(args)

    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    processed = 0
    started = time.time()
    iterable = rows[: args.limit] if args.limit is not None else rows
    for index, row in enumerate(tqdm(iterable, desc="gemma4-rekv-kv-dialogues")):
        if not base.should_keep_row(row, args.selection_mode):
            continue
        rid = base.row_id(row, index)
        if rid in completed:
            continue
        turns = base.normalize_turns(row)
        video_path = base.resolve_video_path(row, args.dataset, args.video_root, video_map)
        if not turns:
            skipped.append({"id": rid, "video_id": row.get("video_id"), "reason": "no_turns"})
            continue
        if video_path is None or not video_path.exists():
            skipped.append({"id": rid, "video_id": row.get("video_id"), "reason": "missing_video", "num_turns": len(turns)})
            continue
        base_record = {
            "id": rid,
            "dataset_id": rid,
            "video_id": row.get("video_id"),
            "num_turns": len(turns),
            "selection_modes": row.get("selection_modes"),
        }
        if args.dry_run:
            result = base_record | {"video_path": str(video_path), "turns": [turn.__dict__ for turn in turns], "dry_run": True}
        else:
            try:
                result = relabel(
                    base_record
                    | base.run_dialogue(
                        adapter=adapter,
                        processor=processor,
                        model=model,
                        video_path=video_path,
                        turns=turns,
                        video_duration=base.safe_float(row.get("video_duration") or row.get("duration")),
                        args=args,
                        run_dir=run_dir,
                        row_key=rid,
                    )
                )
            except Exception as exc:
                if args.debug:
                    import traceback

                    traceback.print_exc()
                skipped.append({"id": rid, "video_id": row.get("video_id"), "reason": type(exc).__name__, "error": str(exc)})
                continue
        results.append(result)
        processed += 1
        with predictions_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")

    base.write_json(run_dir / "predictions.json", results)
    base.write_json(run_dir / "skipped.json", skipped)
    summary = {
        "run_dir": str(run_dir),
        "dataset": str(args.dataset),
        "model": "dry-run" if args.dry_run else str(args.model_path),
        "backend": BACKEND,
        "rekv_version": rekv_common.REKV_VERSION,
        "processed": processed,
        "skipped": len(skipped),
        "elapsed_sec": time.time() - started,
        "avg_generation_sec_per_turn": base.avg_generation_time(results),
        "created_at": datetime.now().isoformat(),
    }
    base.write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
