#!/usr/bin/env python3
"""
StreamMT-Bench construction: single entry point.

Runs the per-video pipeline (ASR -> VLM segment descriptions -> iterative
event merging -> knowledge graph -> MCTS dialogue generation) over all videos
of a video map on one or more GPUs, then collects the best dialogue(s) of
every video into

    <work-dir>/dataset/final_multi_turn_dialogues.json

(same schema as the released benchmark file: a list of
{"id", "video_id", "video_duration", "num_turns", "dialogue": [{"turn", "q",
"a", "timestamp", ...}], ...}).

Typical use (from the package root):

    python construction/run_construction.py --video-map work/video_map.json --gpus 0,1,2,3

    # visual-only variant (separate work dir, ASR is shared)
    python construction/run_construction.py --visual-only --gpus 0,1,2,3

Re-running the same command resumes where it stopped.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

CONSTRUCTION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CONSTRUCTION_DIR))

from run_batch_from_json import (  # noqa: E402  (lightweight, stdlib only)
    PKG_ROOT,
    add_input_args,
    add_pipeline_args,
    resolve_input_args,
    run_parallel_scheduler,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("run_construction")

OUTPUT_PREFIX = "final_multi_turn_dialogues"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build StreamMT-Bench dialogues from videos (full construction pipeline)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_input_args(parser)
    parser.add_argument("--work-dir", default=None,
                        help="Construction work directory (default: work/construction, or "
                             "work/construction_visual_only with --visual-only)")
    parser.add_argument("--asr-dir", default=str(PKG_ROOT / "work" / "asr"),
                        help="Whisper transcripts <video_id>_transcription.json (shared with evaluation)")
    add_pipeline_args(parser)

    group = parser.add_argument_group("final collection")
    group.add_argument("--duration-filter", action="store_true",
                       help="Keep only dialogues of videos longer than --final-min-duration seconds "
                            "in the final dataset")
    group.add_argument("--final-min-duration", type=float, default=1200.0,
                       help="Threshold (seconds) for --duration-filter")
    group.add_argument("--skip-pipeline", action="store_true",
                       help="Do not run the per-video pipeline; only (re)collect the final dataset")
    group.add_argument("--skip-collect", action="store_true",
                       help="Run the per-video pipeline but skip the final collection")
    return parser.parse_args()


def check_work_dir_mode(work_dir: Path, visual_only: bool) -> None:
    """Refuse to mix audio-visual and visual-only outputs in one work dir."""
    marker = work_dir / "construction_config.json"
    if marker.exists():
        with open(marker, encoding="utf-8") as f:
            prev = json.load(f)
        if bool(prev.get("visual_only")) != bool(visual_only):
            raise SystemExit(
                f"{work_dir} was created with visual_only={prev.get('visual_only')}; "
                f"use a different --work-dir for visual_only={visual_only}."
            )
    else:
        work_dir.mkdir(parents=True, exist_ok=True)
        with open(marker, "w", encoding="utf-8") as f:
            json.dump({"visual_only": bool(visual_only)}, f, indent=2)


def collect(work_dir: Path, video_ids, duration_filter: bool, min_duration: float):
    import collect_final_dialogues as cfd

    dataset_dir = work_dir / "dataset"
    rows = cfd.run_collection(
        input_dir=work_dir / "mcts_logs",
        output_dir=dataset_dir,
        output_prefix=OUTPUT_PREFIX,
        video_ids=video_ids,
        all_runs=False,
    )
    if duration_filter:
        kept = [r for r in rows
                if r.get("video_duration") is not None and float(r["video_duration"]) > min_duration]
        logger.info(f"Duration filter (> {min_duration:.0f}s): kept {len(kept)}/{len(rows)} dialogues "
                    f"({len({r['video_id'] for r in kept})} videos)")
        cfd.write_outputs(kept, dataset_dir, OUTPUT_PREFIX)
        rows = kept
    out = dataset_dir / f"{OUTPUT_PREFIX}.json"
    logger.info(f"Final dataset: {out} ({len(rows)} dialogues)")
    return rows


def main():
    args = parse_args()
    if args.disamb_model is None:
        args.disamb_model = args.text_model
    if args.work_dir is None:
        args.work_dir = str(PKG_ROOT / "work" / ("construction_visual_only" if args.visual_only else "construction"))
    work_dir = Path(args.work_dir).resolve()
    args.output_dir = str(work_dir)  # name expected by the batch runner
    args.asr_dir = str(Path(args.asr_dir).resolve())

    subset_requested = bool(args.video_ids or args.video_ids_file)
    videos = {}
    if not args.skip_pipeline or subset_requested:
        videos = resolve_input_args(args)
    logger.info(f"{len(videos)} videos | work dir: {work_dir} | ASR dir: {args.asr_dir} | "
                f"visual_only={args.visual_only}")

    if not args.skip_pipeline:
        if not videos:
            raise SystemExit("No valid video found (check --video-map / --video-manifest / --video-ids)")
        check_work_dir_mode(work_dir, args.visual_only)
        run_parallel_scheduler(videos, args)

    if not args.skip_collect:
        # Restrict to the selected videos only when a subset was requested
        subset = list(videos.keys()) if subset_requested else None
        collect(work_dir, subset, args.duration_filter, args.final_min_duration)


if __name__ == "__main__":
    main()
