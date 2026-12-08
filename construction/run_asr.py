#!/usr/bin/env python3
"""
Batch Whisper ASR over a video map.

Writes ``<asr-dir>/<video_id>_transcription.json`` (standard
``whisper.transcribe()`` output, model ``turbo``, language ``en``) for every
video. This is exactly the file produced by step 1 of the construction
pipeline, and the evaluation code reads the same directory, so running this
script once serves both. Existing transcripts are skipped (resumable).

Examples (from the package root):
    python construction/run_asr.py --video-map work/video_map.json
    # two GPUs in parallel
    CUDA_VISIBLE_DEVICES=0 python construction/run_asr.py --num-shards 2 --shard-id 0 &
    CUDA_VISIBLE_DEVICES=1 python construction/run_asr.py --num-shards 2 --shard-id 1 &
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_speech_whisper import (  # noqa: E402
    WHISPER_MODELS,
    load_whisper_model,
    save_transcription,
    transcribe_video,
    transcription_path,
)
from run_batch_from_json import PKG_ROOT, add_input_args, resolve_input_args  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Whisper ASR for every video in the video map")
    add_input_args(parser)
    parser.add_argument("--asr-dir", default=str(PKG_ROOT / "work" / "asr"),
                        help="Output directory for <video_id>_transcription.json (default: work/asr)")
    parser.add_argument("--model", default="turbo", choices=WHISPER_MODELS, help="Whisper model")
    parser.add_argument("--language", default="en", help="Language code passed to Whisper")
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda:0 (default: Whisper's choice)")
    parser.add_argument("--num-shards", type=int, default=1, help="Split the video list into N shards")
    parser.add_argument("--shard-id", type=int, default=0, help="Shard processed by this process (0-based)")
    parser.add_argument("--overwrite", action="store_true", help="Re-transcribe videos that already have a transcript")
    parser.add_argument("--quiet", action="store_true", help="Do not print segments while transcribing")
    return parser.parse_args()


def main():
    args = parse_args()
    videos = resolve_input_args(args)
    items = list(videos.items())[args.shard_id::args.num_shards]
    asr_dir = Path(args.asr_dir).resolve()
    asr_dir.mkdir(parents=True, exist_ok=True)

    todo = [(vid, path) for vid, path in items
            if args.overwrite or not transcription_path(asr_dir, vid).exists()]
    print(f"{len(items)} videos in this shard, {len(items) - len(todo)} already transcribed, {len(todo)} to do")
    if not todo:
        return

    print(f"Loading Whisper {args.model} ...")
    model = load_whisper_model(args.model, device=args.device)

    failed = []
    for i, (vid, path) in enumerate(todo, 1):
        t0 = time.time()
        print(f"[{i}/{len(todo)}] {vid}: {path}")
        try:
            result = transcribe_video(model, path, language=args.language, verbose=not args.quiet)
            out = save_transcription(result, asr_dir, vid)
            print(f"  -> {out} ({len(result['segments'])} segments, {time.time() - t0:.1f}s)")
        except Exception as exc:  # keep going; report at the end
            print(f"  !! failed: {exc}")
            failed.append(vid)

    if failed:
        print(f"{len(failed)} videos failed: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
