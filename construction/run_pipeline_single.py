#!/usr/bin/env python3
"""
End-to-end StreamMT-Bench construction for a single video.

Steps (each step is skipped when its output already exists, so the script
can be re-run to resume an interrupted video):

  0. Duration filter: videos shorter than ``--min-video-duration`` seconds
     (default 1200 s = 20 min) are skipped (exit code 2).
  1. ASR with Whisper (``<asr-dir>/<video_id>_transcription.json``).
     Speech filter: videos with no speech segment, or whose speech covers
     less than ``--min-speech-ratio`` (default 20%) of the video, are skipped
     (exit code 2). The filter is applied in both the default and the
     ``--visual-only`` variant.
  2. Segment-level descriptions with the VLM (generate_video_description_v2.py).
  3. Iterative event merging with the text LLM (analyze_video_events_iterative.py).
  4. Knowledge graph:
       4.1 triples from event summaries (extract_event_triples_sum.py)
       4.2 key entities (identify_key_entities.py)
       4.3 key-entity-guided triples + disambiguation (extract_key_entity_triples.py)
       4.4 file links expected by the MCTS stage
  5. MCTS dialogue generation (mcts_dialogue_generation/run_mcts_main.py).
  6. Upsert the best dialogues of this video into
     ``<output-dir>/dataset/final_multi_turn_dialogues.json``.

Exit codes: 0 = done, 2 = video skipped by a filter, other = failure.
"""

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen3.5-27B"
EXIT_SKIPPED = 2


def run_command(cmd, cwd=None, env=None):
    """Run a command (list of arguments); exit with its return code on failure."""
    logger.info("Running command: %s", " ".join(shlex.quote(str(c)) for c in cmd))
    try:
        subprocess.check_call([str(c) for c in cmd], cwd=cwd, env=env)
    except subprocess.CalledProcessError as e:
        logger.error(f"Command failed with exit code {e.returncode}")
        sys.exit(e.returncode)


def get_video_duration(video_path: Path) -> float:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return frames / fps if fps > 0 else 0


def build_parser():
    parser = argparse.ArgumentParser(description="End-to-end video-to-dialogue construction pipeline (single video)")

    # Inputs / outputs
    parser.add_argument("--video", required=True, help="Path to the input video file")
    parser.add_argument("--video-id", "--video_id", dest="video_id", default=None,
                        help="Video id used for all output names (default: video file stem)")
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", default="work/construction",
                        help="Construction work directory (all intermediate outputs go here)")
    parser.add_argument("--asr-dir", "--asr_dir", dest="asr_dir", default="work/asr",
                        help="Directory with Whisper transcripts <video_id>_transcription.json "
                             "(shared with the evaluation code)")

    # Models
    parser.add_argument("--device", default="0",
                        help="CUDA device(s) used only if CUDA_VISIBLE_DEVICES is not already set")
    parser.add_argument("--whisper-model", "--whisper_model", dest="whisper_model", default="turbo",
                        help="Whisper model version")
    parser.add_argument("--vl-model", "--vl_model", dest="vl_model", default=DEFAULT_MODEL,
                        help="Vision-language model for segment descriptions (HF id or local path)")
    parser.add_argument("--text-model", "--text_model", dest="text_model", default=DEFAULT_MODEL,
                        help="Text LLM for event analysis, triple extraction and MCTS (HF id or local path)")
    parser.add_argument("--disamb-model", "--disamb_model", dest="disamb_model", default=DEFAULT_MODEL,
                        help="LLM for entity/relation disambiguation (HF id or local path)")

    # Variant / filters
    parser.add_argument("--visual-only", "--visual_only", dest="visual_only", action="store_true",
                        help="Visual-only variant: speech is used for segmentation but not given to the VLM")
    parser.add_argument("--min-video-duration", type=float, default=1200.0,
                        help="Skip videos shorter than this many seconds (default: 1200 = 20 min)")
    parser.add_argument("--min-speech-ratio", type=float, default=0.20,
                        help="Skip videos whose ASR speech covers less than this fraction of the video")

    # MCTS
    parser.add_argument("--mcts-iterations", "--mcts_iterations", dest="mcts_iterations", type=int, default=100,
                        help="Number of MCTS iterations")
    parser.add_argument("--llm-type", "--llm_type", dest="llm_type", default="transformers",
                        choices=["transformers"], help="LLM backend for MCTS (all steps run the models locally with transformers)")
    parser.add_argument("--c-param", "--c_param", dest="c_param", type=float, default=1.0,
                        help="UCT exploration parameter c")
    parser.add_argument("--scoring-scale", "--scoring_scale", dest="scoring_scale", type=int, default=10,
                        help="Judge scoring scale (5 or 10)")

    # Step control (debugging)
    parser.add_argument("--skip-speech", "--skip_speech", dest="skip_speech", action="store_true",
                        help="Skip speech extraction")
    parser.add_argument("--skip-desc", "--skip_desc", dest="skip_desc", action="store_true",
                        help="Skip video description")
    parser.add_argument("--skip-event", "--skip_event", dest="skip_event", action="store_true",
                        help="Skip event analysis")
    parser.add_argument("--skip-kg", "--skip_kg", dest="skip_kg", action="store_true",
                        help="Skip knowledge-graph construction (all sub-steps)")
    parser.add_argument("--skip-mcts", "--skip_mcts", dest="skip_mcts", action="store_true",
                        help="Skip MCTS dialogue generation")
    parser.add_argument("--debug", action="store_true",
                        help="Pass --debug to generate_video_description_v2.py (input tensor debugging)")
    parser.add_argument("--use-global-bank", "--use_global_bank", dest="use_global_bank", action="store_true",
                        help="Pass --use-global-bank to KG extraction; by default local banks are used for disambiguation")
    return parser


def main():
    args = build_parser().parse_args()

    video_path = Path(args.video).resolve()
    if not video_path.exists():
        logger.error(f"Video file not found: {video_path}")
        sys.exit(1)
    video_name = args.video_id or video_path.stem

    # Step 0: duration filter
    init_vid_duration = get_video_duration(video_path)
    if init_vid_duration < args.min_video_duration:
        logger.warning(f"[Skip] Video shorter than {args.min_video_duration / 60:.0f} min "
                       f"({init_vid_duration / 60:.1f} min), probably a bad sample: {video_name}")
        sys.exit(EXIT_SKIPPED)

    base_output_dir = Path(args.output_dir).resolve()

    # Directory layout, keyed by video id (logs/tasks/<video_id>/ is managed by the batch runner)
    dirs = {
        "speech":       Path(args.asr_dir).resolve(),
        "description":  base_output_dir / "video_descriptions",
        "event":        base_output_dir / "event_analysis",
        "kg":           base_output_dir / "knowledge_graph",
        "mcts_output":  base_output_dir / "mcts_outputs",
        "mcts_log":     base_output_dir / "mcts_logs",
        "logs":         base_output_dir / "logs",
        "task_log":     base_output_dir / "logs" / "tasks" / video_name,
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    current_dir = Path(__file__).parent.resolve()
    py = sys.executable
    env = os.environ.copy()
    # If the scheduler already pinned this job to specific GPUs, inherit that;
    # sub-processes then use their local view of the devices.
    if "CUDA_VISIBLE_DEVICES" not in env:
        env["CUDA_VISIBLE_DEVICES"] = args.device
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")

    # =================================================================================
    # Step 1: Speech extraction (Whisper)
    # =================================================================================
    transcript_file = dirs["speech"] / f"{video_name}_transcription.json"

    if not args.skip_speech:
        if transcript_file.exists():
            logger.info(f"[Step 1] Transcript exists, skipping: {transcript_file}")
        else:
            logger.info(f"[Step 1] Extracting speech from {video_name}...")
            run_command([py, "extract_speech_whisper.py",
                         "--video", video_path,
                         "--video-id", video_name,
                         "--output-dir", dirs["speech"],
                         "--model", args.whisper_model], cwd=current_dir, env=env)
    else:
        logger.info("[Step 1] Skipped via argument")

    # Speech filter: skip videos without speech or with too little speech (exit code 2)
    if transcript_file.exists():
        with open(transcript_file, encoding="utf-8") as f:
            trans = json.load(f)
        segments = trans.get("segments", [])
        if len(segments) == 0:
            logger.warning(f"[Skip] No speech segments in the video: {video_name}")
            sys.exit(EXIT_SKIPPED)

        total_speech_duration = sum(seg['end'] - seg['start'] for seg in segments)
        vid_duration = get_video_duration(video_path)
        speech_ratio = total_speech_duration / vid_duration if vid_duration > 0 else 1.0
        if speech_ratio < args.min_speech_ratio:
            logger.warning(f"[Skip] Speech ratio too low ({speech_ratio:.1%} < {args.min_speech_ratio:.0%}), "
                           f"speech: {total_speech_duration:.1f}s / video: {vid_duration:.1f}s: {video_name}")
            sys.exit(EXIT_SKIPPED)

    # =================================================================================
    # Step 2: Segment descriptions (VLM)
    # =================================================================================
    description_file = dirs["description"] / f"{video_name}.json"

    if not args.skip_desc:
        # The file must exist and contain at least one segment
        desc_valid = False
        if description_file.exists():
            try:
                with open(description_file, encoding="utf-8") as f:
                    d = json.load(f)
                if len(d.get("segments", [])) > 0:
                    desc_valid = True
                else:
                    logger.warning(f"[Step 2] Description file has 0 segments, regenerating: {description_file}")
            except Exception:
                logger.warning(f"[Step 2] Description file unreadable, regenerating: {description_file}")

        if desc_valid:
            logger.info(f"[Step 2] Description exists, skipping: {description_file}")
        else:
            logger.info("[Step 2] Generating segment descriptions...")
            cmd = [py, "generate_video_description_v2.py",
                   "--video", video_path,
                   "--transcript", transcript_file,
                   "--output", description_file,
                   "--output-dir", dirs["description"],
                   "--model", args.vl_model]
            if args.visual_only:
                cmd.append("--visual-only")
            if args.debug:
                cmd.append("--debug")
            run_command(cmd, cwd=current_dir, env=env)
    else:
        logger.info("[Step 2] Skipped via argument")

    # =================================================================================
    # Step 3: Event analysis
    # =================================================================================
    event_file = dirs["event"] / f"{video_name}.json"

    if not args.skip_event:
        if event_file.exists():
            logger.info(f"[Step 3] Event analysis exists, skipping: {event_file}")
        else:
            logger.info("[Step 3] Analyzing events...")
            cmd = [py, "analyze_video_events_iterative.py",
                   "--input", description_file,
                   "--output", event_file,
                   "--model", args.text_model,
                   "--thinking"]
            if args.visual_only:
                cmd.append("--visual-only")
            run_command(cmd, cwd=current_dir, env=env)
    else:
        logger.info("[Step 3] Skipped via argument")

    # =================================================================================
    # Step 4: Knowledge graph construction
    # All KG files live under knowledge_graph/<video_id>/
    # =================================================================================
    kg_dir = dirs["kg"] / video_name
    kg_dir.mkdir(parents=True, exist_ok=True)

    sum_triples_file = kg_dir / "event_triples.json"         # 4.1 done marker
    key_entities_file = kg_dir / "key_entities.json"         # 4.2 done marker
    final_kg_file = kg_dir / "event_triples_merged.json"     # step 4 done marker

    if not args.skip_kg:
        if final_kg_file.exists():
            logger.info(f"[Step 4] Knowledge graph exists, skipping: {final_kg_file}")
        else:
            # 4.1 Summary triples
            if sum_triples_file.exists():
                logger.info(f"[Step 4.1] Summary triples exist, skipping: {sum_triples_file}")
            else:
                logger.info("[Step 4.1] Extracting summary triples...")
                cmd = [py, "extract_event_triples_sum.py",
                       "--input", event_file,
                       "--output-dir", kg_dir,
                       "--extract-model", args.text_model,
                       "--disamb-model", args.disamb_model]
                if args.use_global_bank:
                    cmd.append("--use-global-bank")
                run_command(cmd, cwd=current_dir, env=env)

            # 4.2 Key entities
            if key_entities_file.exists():
                logger.info(f"[Step 4.2] Key entities exist, skipping: {key_entities_file}")
            else:
                logger.info("[Step 4.2] Identifying key entities...")
                run_command([py, "identify_key_entities.py",
                             "--input", sum_triples_file,
                             "--output", key_entities_file,
                             "--top-k", "100",
                             "--min-events", "1"], cwd=current_dir, env=env)

            # 4.3 Key-entity-guided triples + merge
            logger.info("[Step 4.3] Extracting detailed triples and merging...")
            cmd = [py, "extract_key_entity_triples.py",
                   "--events-input", event_file,
                   "--key-entities-input", key_entities_file,
                   "--summary-triples-input", sum_triples_file,
                   "--output-dir", kg_dir,
                   "--extract-model", args.text_model,
                   "--disamb-model", args.disamb_model]
            if args.use_global_bank:
                cmd.append("--use-global-bank")
            run_command(cmd, cwd=current_dir, env=env)

        # 4.4 Links read by MCTS: key_triples.json, key_entities_cross_event.json
        link_triples = kg_dir / "key_triples.json"
        if final_kg_file.exists() and not link_triples.exists():
            logger.info("[Step 4.4] Creating symlink: key_triples.json -> event_triples_merged.json")
            link_triples.symlink_to("event_triples_merged.json")

        link_entities = kg_dir / "key_entities_cross_event.json"
        if link_entities.is_symlink() or link_entities.exists():
            try:
                link_entities.unlink()
            except Exception as e:
                logger.warning(f"Failed to unlink {link_entities}: {e}")
        if key_entities_file.exists():
            logger.info("[Step 4.4] Creating symlink: key_entities_cross_event.json -> key_entities.json")
            link_entities.symlink_to("key_entities.json")
    else:
        logger.info("[Step 4] Skipped via argument")

    # =================================================================================
    # Step 5: MCTS dialogue generation
    # Per-video directories: mcts_outputs/<video_id>/  mcts_logs/<video_id>/
    # =================================================================================
    mcts_out_dir = dirs["mcts_output"] / video_name
    mcts_log_dir = dirs["mcts_log"] / video_name

    if not args.skip_mcts:
        # Done if mcts_outputs/<video_id>/ already contains mcts_dialogues_*.json
        existing_dialogues = list(mcts_out_dir.glob("mcts_dialogues_*.json")) if mcts_out_dir.exists() else []
        if existing_dialogues:
            logger.info(f"[Step 5] MCTS output exists, skipping: {existing_dialogues[0]}")
        else:
            logger.info("[Step 5] Running MCTS dialogue generation...")
            if not kg_dir.exists():
                logger.error(f"KG directory not found: {kg_dir}. Cannot run MCTS.")
                sys.exit(1)
            mcts_out_dir.mkdir(parents=True, exist_ok=True)
            mcts_log_dir.mkdir(parents=True, exist_ok=True)
            cmd_mcts = [py, "mcts_dialogue_generation/run_mcts_main.py",
                        "--data_dir", kg_dir,
                        "--event_analysis_dir", dirs["event"],
                        "--output_dir", mcts_out_dir,
                        "--log_dir", mcts_log_dir,
                        "--video_id", video_name,
                        "--num_iterations", args.mcts_iterations,
                        "--llm_type", args.llm_type,
                        "--model_path", args.text_model,
                        "--c_param", args.c_param,
                        "--scoring_scale", args.scoring_scale,
                        "--auto_resume"]
            try:
                subprocess.check_call([str(c) for c in cmd_mcts], cwd=current_dir, env=env)
            except subprocess.CalledProcessError as e:
                # One retry; --auto_resume continues from the latest checkpoint
                logger.warning(f"MCTS step failed (exit {e.returncode}), retrying once after 5s...")
                time.sleep(5)
                run_command(cmd_mcts, cwd=current_dir, env=env)
    else:
        logger.info("[Step 5] Skipped via argument")

    # =================================================================================
    # Step 6: Upsert this video's best dialogues into <output-dir>/dataset/
    # Output: final_multi_turn_dialogues.{json,jsonl} + _summary.json
    # Concurrency-safe (flock + atomic writes).
    # =================================================================================
    dataset_dir = base_output_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    mcts_logs_dir = dirs["mcts_log"]
    if not mcts_logs_dir.exists() or not any(mcts_logs_dir.glob(f"{video_name}/**/final_results.json")):
        logger.warning(f"[Step 6] No final_results.json found for {video_name} under {mcts_logs_dir}, "
                       "skipping dataset aggregation.")
    else:
        logger.info(f"[Step 6] Merging {video_name} into dataset -> {dataset_dir}/final_multi_turn_dialogues.*")
        try:
            sys.path.insert(0, str(current_dir))
            from collect_final_dialogues import merge_video_into_dataset

            merge_video_into_dataset(
                input_dir=mcts_logs_dir,
                output_dir=dataset_dir,
                video_id=video_name,
                output_prefix="final_multi_turn_dialogues",
                all_runs=False,
            )
        except SystemExit as exc:
            logger.warning(f"[Step 6] Dataset aggregation skipped: {exc}")
        except Exception as exc:
            logger.error(f"[Step 6] Dataset aggregation failed: {exc}", exc_info=True)

    logger.info("Pipeline completed successfully!")
    logger.info(f"Final outputs are in: {base_output_dir}")


if __name__ == "__main__":
    main()
