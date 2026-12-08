#!/usr/bin/env python3
"""Scan the videos root and write work/video_map.json ({video_id: absolute path}).

Each video is first looked up at its canonical <videos-root>/<relative_path>; if it
is not there, any file under the videos root whose name stem equals the video ID
(or the AMI mirror name <meeting>.<camera>) is used instead.  The resulting map is
what the evaluation code consumes.  AMI meeting audio is not part of the map; it
lives at <videos-root>/AMI_Corpus/audio/<meeting>.wav (see DATASETS.md).
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from common import DEFAULT_WORK_DIR, base_parser, exists_nonempty, log, main_guard, select_entries, target_path

VIDEO_EXT = {".mp4", ".mkv", ".avi", ".webm", ".mov"}


def main() -> int:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--output", type=Path, default=DEFAULT_WORK_DIR / "video_map.json")
    p.add_argument("--no-scan", action="store_true", help="Only use canonical paths; do not scan for stragglers.")
    args = p.parse_args()

    entries = select_entries(args, None)
    root = Path(args.videos_root)
    vmap: dict[str, str] = {}
    pending = []
    for e in entries:
        t = target_path(args, e)
        if exists_nonempty(t):
            vmap[e["video_id"]] = str(t.resolve())
        else:
            pending.append(e)
    if pending and not args.no_scan and root.is_dir():
        stems: dict[str, Path] = {}
        for dirpath, dirnames, files in os.walk(root, followlinks=True):
            dirnames[:] = [d for d in dirnames if d != "_staging"]
            for f in files:
                stem, ext = os.path.splitext(f)
                if ext.lower() in VIDEO_EXT and not f.endswith(".partial"):
                    stems.setdefault(stem, Path(dirpath) / f)
        still = []
        for e in pending:
            keys = [e["video_id"]]
            if e["source"] == "AMI Meeting Corpus":
                keys.append(f"{e['source_key']['meeting_id']}.{e['source_key']['camera']}")
            hit = next((stems[k] for k in keys if k in stems and stems[k].stat().st_size > 0), None)
            if hit:
                vmap[e["video_id"]] = str(hit.resolve())
            else:
                still.append(e)
        pending = still

    log(f"found {len(vmap)}/{len(entries)} videos under {root}")
    ami_audio = {e["audio_relative_path"] for e in entries if e.get("audio_relative_path")}
    if ami_audio:
        have = sum(exists_nonempty(root / a) for a in ami_audio)
        log(f"AMI meeting audio: {have}/{len(ami_audio)} present under {root / 'AMI_Corpus' / 'audio'} "
            f"(set STREAMCHAT_AMI_AUDIO_ROOT to this directory for the evaluation runners)")
    for s, n in Counter(e["source"] for e in pending).most_common():
        log(f"  missing {n:4d} from {s}")
    if args.dry_run:
        log(f"[dry-run] would write {args.output}")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(vmap.items())), f, indent=1, ensure_ascii=False)
        f.write("\n")
    if pending:
        miss = args.output.with_name("missing_videos.txt")
        miss.write_text("".join(f"{e['video_id']}\t{e['source']}\t{e['relative_path']}\n" for e in pending),
                        encoding="utf-8")
        log(f"wrote {args.output} and {miss}")
    else:
        log(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    main_guard(main)
