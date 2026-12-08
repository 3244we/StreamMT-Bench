#!/usr/bin/env python3
"""
Multi-GPU batch runner for the per-video construction pipeline.

* Reads the video list from a JSON video map ``{video_id: video_path}``
  (``work/video_map.json``, written by ``scripts/download/build_video_map.py``)
  or from the release manifest (``data/video_manifest.json``) + a videos root.
* Runs ``run_pipeline_single.py`` for every video, one job per GPU group
  (``--gpus-per-job`` GPUs each, exposed through CUDA_VISIBLE_DEVICES).
* Keeps a checkpoint (``<work-dir>/logs/batch_checkpoint[_shardK].json``) with the
  completed / failed / skipped videos, per-video logs under
  ``<work-dir>/logs/tasks/<video_id>/`` and an overall progress log with ETA.

Re-running the same command resumes: completed and filter-skipped videos are
not started again (unless ``--no-skip-processed``), failed videos are retried,
and inside each video every finished step is skipped.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PKG_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "Qwen/Qwen3.5-27B"
EXIT_SKIPPED = 2


# ---------------------------------------------------------------------------
# Video list
# ---------------------------------------------------------------------------

def _read_id_file(path) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def load_videos(video_map: Optional[str] = None,
                video_manifest: Optional[str] = None,
                videos_root: Optional[str] = None,
                video_ids: Optional[Iterable[str]] = None,
                video_ids_file: Optional[str] = None) -> Dict[str, str]:
    """Return an ordered ``{video_id: absolute video path}`` dict.

    Exactly one of ``video_map`` (JSON object ``{video_id: path}``) or
    ``video_manifest`` (JSON list of ``{video_id, relative_path, ...}``, paths
    resolved against ``videos_root``) is used; ``video_map`` wins if both are
    given. ``video_ids`` / ``video_ids_file`` restrict the selection (order
    follows the id list). Missing files are reported and dropped.
    """
    videos: Dict[str, str] = {}
    if video_map:
        with open(video_map, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Video map must be a JSON object {{video_id: path}}: {video_map}")
        for vid, path in data.items():
            videos[str(vid)] = str(Path(path).expanduser().resolve())
    elif video_manifest:
        if not videos_root:
            raise ValueError("--videos-root is required together with --video-manifest")
        with open(video_manifest, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):  # tolerate {"videos": [...]}
            data = data.get("videos", [])
        root = Path(videos_root).expanduser().resolve()
        for item in data:
            vid = str(item["video_id"])
            videos[vid] = str((root / item["relative_path"]).resolve())
    else:
        raise ValueError("Either a video map or a video manifest must be given")

    wanted: Optional[List[str]] = None
    if video_ids:
        wanted = [str(v) for v in video_ids]
    if video_ids_file:
        wanted = (wanted or []) + _read_id_file(video_ids_file)
    if wanted is not None:
        unknown = [v for v in wanted if v not in videos]
        for v in unknown:
            logger.warning(f"Video id not in the video list, ignored: {v}")
        videos = {v: videos[v] for v in dict.fromkeys(wanted) if v in videos}

    valid: Dict[str, str] = {}
    for vid, path in videos.items():
        if Path(path).exists():
            valid[vid] = path
        else:
            logger.warning(f"Video file not found, skipped: {vid} -> {path}")
    return valid


# ---------------------------------------------------------------------------
# Checkpoint / completion
# ---------------------------------------------------------------------------

def get_gpu_info() -> dict:
    """Return {gpu_index: description}; empty dict if nvidia-smi is unavailable."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10
        )
        gpu_info = {}
        for line in result.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 3:
                gpu_info[int(parts[0])] = f"{parts[1]} ({int(parts[2]) / 1024:.0f}GB)"
        return gpu_info
    except Exception:
        return {}


def check_video_completed(video_id: str, output_dir) -> bool:
    """A video is complete when its merged KG and an MCTS dialogue file exist:
    knowledge_graph/<id>/event_triples_merged.json and
    mcts_outputs/<id>/mcts_dialogues_*.json."""
    output_path = Path(output_dir)
    if not (output_path / "knowledge_graph" / video_id / "event_triples_merged.json").exists():
        return False
    mcts_output_dir = output_path / "mcts_outputs" / video_id
    return mcts_output_dir.exists() and bool(list(mcts_output_dir.glob("mcts_dialogues_*.json")))


def load_checkpoint(checkpoint_file: Path) -> dict:
    empty = {"completed": [], "failed": [], "skipped": [], "last_update": None}
    if not checkpoint_file.exists():
        return empty
    try:
        with open(checkpoint_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for key in ("completed", "failed", "skipped"):
            data.setdefault(key, [])
        return data
    except Exception as e:
        logger.warning(f"Failed to read checkpoint file ({e}); starting a new one")
        return empty


def save_checkpoint(checkpoint_file: Path, completed, failed, skipped):
    data = {
        "completed": sorted(completed),
        "failed": sorted(failed),
        "skipped": sorted(skipped),  # skipped by a filter (too short / no or too little speech)
        "last_update": datetime.now().isoformat(),
    }
    try:
        tmp = checkpoint_file.with_suffix(".json.tmp")
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, checkpoint_file)
    except Exception as e:
        logger.error(f"Failed to save checkpoint file: {e}")


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------

def build_command(video_id: str, video_path: str, args) -> List[str]:
    """Command line for run_pipeline_single.py.

    Each job gets its own CUDA_VISIBLE_DEVICES, so the child process always
    sees local devices starting at 0.
    """
    cmd = [
        sys.executable, "-u", "run_pipeline_single.py",
        "--video", video_path,
        "--video-id", video_id,
        "--output-dir", str(Path(args.output_dir).resolve()),
        "--asr-dir", str(Path(args.asr_dir).resolve()),
        "--device", "0",
        "--whisper-model", args.whisper_model,
        "--vl-model", args.vl_model,
        "--text-model", args.text_model,
        "--disamb-model", args.disamb_model,
        "--mcts-iterations", str(args.mcts_iterations),
        "--llm-type", args.llm_type,
        "--c-param", str(args.c_param),
        "--scoring-scale", str(args.scoring_scale),
        "--min-video-duration", str(args.min_video_duration),
        "--min-speech-ratio", str(args.min_speech_ratio),
    ]
    if getattr(args, "use_global_bank", False):
        cmd.append("--use-global-bank")
    if getattr(args, "visual_only", False):
        cmd.append("--visual-only")
    return cmd


def make_gpu_groups(gpus: List[str], gpus_per_job: int) -> List[str]:
    """Split the GPU list into CUDA_VISIBLE_DEVICES strings of ``gpus_per_job`` GPUs."""
    if gpus_per_job < 1:
        raise ValueError("--gpus-per-job must be >= 1")
    groups = [gpus[i:i + gpus_per_job] for i in range(0, len(gpus), gpus_per_job)]
    groups = [g for g in groups if len(g) == gpus_per_job]
    if not groups:
        raise ValueError(f"Not enough GPUs ({len(gpus)}) for --gpus-per-job {gpus_per_job}")
    return [",".join(g) for g in groups]


def run_parallel_scheduler(videos: Dict[str, str], args) -> dict:
    """Run one pipeline job per GPU group until all videos are processed.

    Returns the final checkpoint content.
    """
    output_dir = Path(args.output_dir).resolve()
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    num_shards = getattr(args, "num_shards", 1)
    checkpoint_file = log_dir / ("batch_checkpoint.json" if num_shards <= 1
                                 else f"batch_checkpoint_shard{args.shard_id}.json")

    checkpoint_data = load_checkpoint(checkpoint_file)
    completed_set = set(checkpoint_data["completed"])
    failed_set = set(checkpoint_data["failed"])
    skipped_set = set(checkpoint_data["skipped"])

    queue = list(videos.items())
    if args.skip_processed:
        remaining = []
        n_skip = 0
        for vid, path in queue:
            if vid in completed_set:
                n_skip += 1
            elif vid in skipped_set:
                n_skip += 1
                logger.info(f"Skipping (filtered out earlier): {vid}")
            elif check_video_completed(vid, output_dir):
                # outputs exist even though the checkpoint does not list them
                completed_set.add(vid)
                n_skip += 1
            else:
                remaining.append((vid, path))
        logger.info(f"Resume: {len(queue)} videos, {n_skip} already completed/filtered, {len(remaining)} to run")
        queue = remaining

    total = len(queue)
    if total == 0:
        logger.info("All videos are already processed")
        save_checkpoint(checkpoint_file, completed_set, failed_set, skipped_set)
        return load_checkpoint(checkpoint_file)

    gpu_groups = make_gpu_groups([g.strip() for g in str(args.gpus).split(",") if g.strip()], args.gpus_per_job)
    gpu_info = get_gpu_info()
    for g in gpu_groups:
        desc = ", ".join(gpu_info.get(int(i), "unknown") for i in g.split(",") if i.isdigit())
        logger.info(f"  worker on GPU(s) {g}: {desc}")
    logger.info(f"Processing {total} videos with {len(gpu_groups)} parallel worker(s)")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    master_log_file = log_dir / f"batch_progress_{timestamp}.log"
    file_handler = logging.FileHandler(master_log_file)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    logger.info(f"Progress log: {master_log_file}")
    logger.info(f"Checkpoint: {checkpoint_file}")

    tasks_log_dir = log_dir / "tasks"
    tasks_log_dir.mkdir(parents=True, exist_ok=True)

    running = {}  # gpu_group -> (process, video_id, start_time, log_handle)
    n_done = n_failed = 0
    task_durations = []
    start_time_global = time.time()
    pipeline_dir = Path(__file__).resolve().parent

    try:
        while queue or running:
            # 1. Poll running jobs
            for group in list(running.keys()):
                process, vid, start_time, fh = running[group]
                ret_code = process.poll()
                if ret_code is None:
                    continue
                fh.close()
                duration = time.time() - start_time
                task_durations.append(duration)
                avg_time = sum(task_durations) / len(task_durations)
                remaining_tasks = len(queue) + len(running) - 1
                eta_str = str(timedelta(seconds=int(remaining_tasks / len(gpu_groups) * avg_time)))

                if ret_code == 0:
                    n_done += 1
                    completed_set.add(vid)
                    failed_set.discard(vid)
                    logger.info(f"✓ [GPU {group}] done: {vid} ({duration:.1f}s) [{n_done + n_failed}/{total}] ETA {eta_str}")
                elif ret_code == EXIT_SKIPPED:
                    n_done += 1
                    skipped_set.add(vid)
                    failed_set.discard(vid)
                    logger.info(f"⊘ [GPU {group}] filtered out: {vid} ({duration:.1f}s) [{n_done + n_failed}/{total}] ETA {eta_str}")
                else:
                    n_failed += 1
                    failed_set.add(vid)
                    logger.error(f"✗ [GPU {group}] failed: {vid} (exit code {ret_code}) [{n_failed} failed] ETA {eta_str}")

                save_checkpoint(checkpoint_file, completed_set, failed_set, skipped_set)
                del running[group]

            # 2. Start new jobs on idle GPU groups
            for group in gpu_groups:
                if group in running or not queue:
                    continue
                vid, path = queue.pop(0)
                task_dir = tasks_log_dir / vid
                task_dir.mkdir(parents=True, exist_ok=True)
                task_log_file = task_dir / f"{vid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
                logger.info(f"▶ [GPU {group}] start: {vid} ({len(queue)} queued) -> log: {task_log_file}")

                proc_env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'CUDA_VISIBLE_DEVICES': group}
                fh = open(task_log_file, 'w')
                process = subprocess.Popen(
                    build_command(vid, path, args),
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    cwd=pipeline_dir,
                    env=proc_env,
                )
                running[group] = (process, vid, time.time(), fh)

            time.sleep(2)
    finally:
        logger.removeHandler(file_handler)
        file_handler.close()

    total_time = time.time() - start_time_global
    logger.info("=" * 60)
    logger.info(f"Batch finished in {timedelta(seconds=int(total_time))}")
    logger.info(f"  finished this run: {n_done}/{total} (incl. filtered), failed: {n_failed}/{total}")
    logger.info(f"  total completed: {len(completed_set)}, filtered out: {len(skipped_set)}, failed: {len(failed_set)}")
    if task_durations:
        logger.info(f"  average time per video: {sum(task_durations) / len(task_durations):.1f}s")
    logger.info(f"  checkpoint: {checkpoint_file}")
    logger.info("=" * 60)
    return load_checkpoint(checkpoint_file)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def add_pipeline_args(parser: argparse.ArgumentParser) -> None:
    """Arguments forwarded to run_pipeline_single.py (shared with run_construction.py)."""
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU indices, e.g. 0,1,2,3")
    parser.add_argument("--gpus-per-job", type=int, default=1,
                        help="GPUs per video job (e.g. 2 for a 27B model on 48GB GPUs)")
    parser.add_argument("--whisper-model", default="turbo", help="Whisper model for ASR")
    parser.add_argument("--vl-model", default=DEFAULT_MODEL,
                        help="Vision-language model for segment descriptions (HF id or local path)")
    parser.add_argument("--text-model", default=DEFAULT_MODEL,
                        help="Text LLM for event analysis, KG extraction, event importance, "
                             "video summary and MCTS (HF id or local path)")
    parser.add_argument("--disamb-model", default=None,
                        help="LLM for entity/relation disambiguation (default: same as --text-model)")
    parser.add_argument("--mcts-iterations", type=int, default=100, help="MCTS iterations per video")
    parser.add_argument("--llm-type", default="transformers", choices=["transformers"],
                        help="LLM backend for MCTS (all steps run the models locally with transformers)")
    parser.add_argument("--c-param", type=float, default=1.0, help="UCT exploration parameter c")
    parser.add_argument("--scoring-scale", type=int, default=10, help="Judge scoring scale (5 or 10)")
    parser.add_argument("--use-global-bank", action="store_true",
                        help="Use the global entity bank for KG disambiguation (default: local banks; "
                             "the global bank is still updated)")
    parser.add_argument("--visual-only", action="store_true",
                        help="Build the visual-only variant (no speech text in the VLM prompt)")
    parser.add_argument("--min-video-duration", type=float, default=1200.0,
                        help="Skip videos shorter than this many seconds (default: 1200 = 20 min)")
    parser.add_argument("--min-speech-ratio", type=float, default=0.20,
                        help="Skip videos whose speech covers less than this fraction of the video")
    parser.add_argument("--no-skip-processed", dest="skip_processed", action="store_false",
                        help="Re-launch videos listed as completed/filtered in the checkpoint")


def add_input_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--video-map", default=None,
                        help="JSON {video_id: video_path} (default: work/video_map.json)")
    parser.add_argument("--video-manifest", default=None,
                        help="Release manifest (data/video_manifest.json); used with --videos-root "
                             "instead of --video-map")
    parser.add_argument("--videos-root", default=None,
                        help="Root directory for relative_path entries of --video-manifest")
    parser.add_argument("--video-ids", nargs="+", default=None, help="Only process these video ids")
    parser.add_argument("--video-ids-file", default=None, help="Text file with one video id per line")


def resolve_input_args(args) -> Dict[str, str]:
    video_map = args.video_map
    if video_map is None and args.video_manifest is None:
        video_map = str(PKG_ROOT / "work" / "video_map.json")
    return load_videos(video_map=video_map, video_manifest=args.video_manifest,
                       videos_root=args.videos_root, video_ids=args.video_ids,
                       video_ids_file=args.video_ids_file)


def parse_args():
    parser = argparse.ArgumentParser(description="Run the construction pipeline over many videos (multi-GPU)")
    add_input_args(parser)
    parser.add_argument("--output-dir", default=str(PKG_ROOT / "work" / "construction"),
                        help="Construction work directory")
    parser.add_argument("--asr-dir", default=str(PKG_ROOT / "work" / "asr"),
                        help="Directory for Whisper transcripts (shared with evaluation)")
    add_pipeline_args(parser)
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Split the video list into N shards (for running on several machines)")
    parser.add_argument("--shard-id", type=int, default=0, help="Shard processed by this machine (0-based)")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.disamb_model is None:
        args.disamb_model = args.text_model
    videos = resolve_input_args(args)
    logger.info(f"Loaded {len(videos)} videos")
    if args.num_shards > 1:
        items = list(videos.items())[args.shard_id::args.num_shards]
        videos = dict(items)
        logger.info(f"Shard {args.shard_id}/{args.num_shards}: {len(videos)} videos")
    if not videos:
        logger.warning("No valid video found")
        sys.exit(0)
    run_parallel_scheduler(videos, args)


if __name__ == "__main__":
    main()
