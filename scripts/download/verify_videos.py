#!/usr/bin/env python3
"""Verify that every needed video is present and has the expected duration.

For each manifest entry (optionally restricted with --split/--source) the video
is resolved from --video-map (default work/video_map.json, if it exists) or from
<videos-root>/<relative_path>, and its container duration is read with ffprobe.
A video passes when |duration - duration_sec| <= max(--tol-sec, --tol-frac * duration_sec).
duration_sec in the manifest was measured on the copies used to build the
benchmark; re-downloads from YouTube can differ by a few seconds.  For AMI, the
separate meeting audio (audio_relative_path) is checked the same way.

--dry-run checks presence only (no ffprobe).  A JSON report is written to
work/verify_report.json.  Exit code: 0 if all checked videos pass, 1 otherwise.
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import (DEFAULT_WORK_DIR, base_parser, canonical_source, exists_nonempty, ffprobe_duration, log,
                    main_guard, select_entries, target_path)


def main() -> int:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--source", default=None, help="Restrict to one source.")
    p.add_argument("--video-map", type=Path, default=DEFAULT_WORK_DIR / "video_map.json")
    p.add_argument("--tol-sec", type=float, default=5.0)
    p.add_argument("--tol-frac", type=float, default=0.02)
    p.add_argument("--ffprobe", default="ffprobe")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--report", type=Path, default=DEFAULT_WORK_DIR / "verify_report.json")
    args = p.parse_args()

    if not args.dry_run and shutil.which(args.ffprobe) is None:
        raise SystemExit("ffprobe not found (install ffmpeg) or use --dry-run for a presence-only check")
    entries = select_entries(args, canonical_source(args.source) if args.source else None)
    vmap = {}
    if args.video_map and Path(args.video_map).is_file():
        with open(args.video_map, encoding="utf-8") as f:
            vmap = json.load(f)
        log(f"using video map {args.video_map} ({len(vmap)} entries)")

    def resolve(e: dict) -> Path:
        return Path(vmap[e["video_id"]]) if e["video_id"] in vmap else target_path(args, e)

    def check(e: dict) -> dict:
        path = resolve(e)
        row = {"video_id": e["video_id"], "source": e["source"], "path": str(path),
               "expected_sec": e["duration_sec"]}
        if not exists_nonempty(path):
            row["status"] = "missing"
            return row
        if args.dry_run:
            row["status"] = "present"
            return row
        d = ffprobe_duration(path, args.ffprobe)
        row["duration_sec"] = d
        if d is None:
            row["status"] = "unreadable"
        else:
            tol = max(args.tol_sec, args.tol_frac * e["duration_sec"])
            row["status"] = "ok" if abs(d - e["duration_sec"]) <= tol else "duration_mismatch"
        return row

    def check_audio(e: dict) -> dict:
        path = Path(args.videos_root) / e["audio_relative_path"]
        row = {"video_id": e["video_id"] + " (audio)", "source": e["source"], "path": str(path),
               "expected_sec": e["audio_duration_sec"]}
        if not exists_nonempty(path):
            row["status"] = "missing"
        elif args.dry_run:
            row["status"] = "present"
        else:
            d = ffprobe_duration(path, args.ffprobe)
            row["duration_sec"] = d
            tol = max(args.tol_sec, args.tol_frac * e["audio_duration_sec"])
            row["status"] = "unreadable" if d is None else ("ok" if abs(d - e["audio_duration_sec"]) <= tol
                                                            else "duration_mismatch")
        return row

    seen_audio, audio_entries = set(), []
    for e in entries:
        if e.get("audio_relative_path") and e["audio_relative_path"] not in seen_audio:
            seen_audio.add(e["audio_relative_path"])
            audio_entries.append(e)
    with ThreadPoolExecutor(max(1, args.workers)) as ex:
        rows = list(ex.map(check, entries)) + list(ex.map(check_audio, audio_entries))
    status = Counter(r["status"] for r in rows)
    log(f"checked {len(rows)} videos: {dict(status)}")
    bad = [r for r in rows if r["status"] not in ("ok", "present")]
    per_src = Counter(r["source"] for r in bad)
    for s, n in per_src.most_common():
        log(f"  {s}: {n} problem(s)")
    for r in bad[:30]:
        extra = f" got {r['duration_sec']:.1f}s, expected {r['expected_sec']:.1f}s" if r.get("duration_sec") else ""
        log(f"    [{r['status']}] {r['video_id']}{extra}")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump({"summary": dict(status), "problems": bad}, f, indent=1, ensure_ascii=False)
        f.write("\n")
    log(f"report: {args.report}")
    return 1 if bad else 0


if __name__ == "__main__":
    main_guard(main)
