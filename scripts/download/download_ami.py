#!/usr/bin/env python3
"""Download the AMI Meeting Corpus videos (and meeting audio) used by StreamMT-Bench.

Each StreamMT-Bench AMI video is a single camera view of one meeting
(video_id = <meeting>_<camera>, e.g. EN2001a_Corner).  The official mirror stores it as
<base>/<meeting>/video/<meeting>.<camera>.avi; we save it as
AMI_Corpus/videos/<meeting>_<camera>.avi.

The AMI .avi files have no usable audio track.  The speech used by StreamMT-Bench is
the meeting's headset mix, <base>/<meeting>/audio/<meeting>.Mix-Headset.wav, saved as
AMI_Corpus/audio/<meeting>.wav next to the videos folder (the layout the construction
and evaluation code expect; for the evaluation runners set
STREAMCHAT_AMI_AUDIO_ROOT=<videos-root>/AMI_Corpus/audio).
"""
from common import (base_parser, http_download, log, main_guard, report_failures, select_entries,
                    split_todo, target_path)
from pathlib import Path

SOURCE = "AMI Meeting Corpus"
DEFAULT_BASE = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"


def main() -> int:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--base-url", default=DEFAULT_BASE,
                   help="AMI mirror base URL (try the http:// variant if https fails).")
    p.add_argument("--no-audio", action="store_true", help="Skip the Mix-Headset meeting audio.")
    p.add_argument("--audio-only", action="store_true", help="Only fetch the meeting audio.")
    args = p.parse_args()
    base = args.base_url.rstrip("/")
    entries = select_entries(args, SOURCE)
    failed = []

    if not args.audio_only:
        todo, present = split_todo(args, entries)
        log(f"{SOURCE} videos: {len(entries)} selected, {present} present, {len(todo)} to download")
        for i, e in enumerate(todo, 1):
            mid, cam = e["source_key"]["meeting_id"], e["source_key"]["camera"]
            if not args.dry_run:
                log(f"[{i}/{len(todo)}] {mid}.{cam}.avi")
            if not http_download(f"{base}/{mid}/video/{mid}.{cam}.avi", target_path(args, e), dry_run=args.dry_run):
                failed.append(e["video_id"])

    if not args.no_audio:
        audio = {}
        for e in entries:  # several camera views can share one meeting
            audio.setdefault(e["source_key"]["meeting_id"], Path(args.videos_root) / e["audio_relative_path"])
        todo_a = {m: d for m, d in audio.items() if not (d.is_file() and d.stat().st_size > 0)}
        log(f"{SOURCE} audio (Mix-Headset): {len(audio)} meetings, {len(audio) - len(todo_a)} present, "
            f"{len(todo_a)} to download")
        for i, (mid, dst) in enumerate(sorted(todo_a.items()), 1):
            if not args.dry_run:
                log(f"[{i}/{len(todo_a)}] {mid}.Mix-Headset.wav")
            if not http_download(f"{base}/{mid}/audio/{mid}.Mix-Headset.wav", dst, dry_run=args.dry_run):
                failed.append(f"{mid} (audio)")
    return report_failures(SOURCE, failed)


if __name__ == "__main__":
    main_guard(main)
