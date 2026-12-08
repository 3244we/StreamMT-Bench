#!/usr/bin/env python3
"""Pick the StreamMT-Bench videos out of a dataset you have already downloaded in full.

Given the directory of a full (extracted) copy of a source dataset, this script
locates every needed video and links/copies it into the canonical layout
<videos-root>/<relative_path>.  Matching tries, in order: the original
repository/archive sub-path, the canonical relative path, and finally the file
name anywhere under --source-dir.  For AMI, the meeting audio (<meeting>.wav or
<meeting>.Mix-Headset.wav) is also placed at its audio_relative_path.  For SoccerNet, either already-merged
<game>.mkv files or the raw halves (<league>/<season>/<game>/1_224p.mkv and
2_224p.mkv) are accepted; halves are merged with ffmpeg.

Examples:
    python scripts/download/select_videos.py --source Video-MME --source-dir /data/Video-MME
    python scripts/download/select_videos.py --source ami --source-dir /data/AMI --mode copy
    python scripts/download/select_videos.py --source all --source-dir /data   # one parent dir with all datasets
"""
from __future__ import annotations

import os
import shutil
from collections import Counter
from pathlib import Path

from common import (SOURCES, base_parser, canonical_source, exists_nonempty, log, main_guard, select_entries,
                    target_path)

VIDEO_EXT = {".mp4", ".mkv", ".avi", ".webm", ".mov", ".wav"}  # .wav: AMI meeting audio


def candidate_subpaths(e: dict) -> list[str]:
    sk = e["source_key"]
    subs = [sk.get("path_in_repo"), sk.get("path_in_archive"), e["relative_path"],
            e["relative_path"].split("/", 1)[1]]
    if e["source"] == "VideoEval-Pro":
        subs.append("videos/" + sk["path_in_archive"])
    if e["source"] == "MLVU":
        subs.append("video_data/" + sk["path_in_repo"])
    if e["source"] == "SoccerNet":
        subs.append(sk["game_path"] + ".mkv")
    return [s for s in subs if s]


def candidate_names(e: dict) -> list[str]:
    names = [os.path.basename(e["relative_path"])]
    sk = e["source_key"]
    if e["source"] == "AMI Meeting Corpus":
        names.append(f"{sk['meeting_id']}.{sk['camera']}.avi")
    return names


def build_index(root: Path) -> dict[str, list[Path]]:
    idx: dict[str, list[Path]] = {}
    for dirpath, _, files in os.walk(root, followlinks=True):
        for f in files:
            if os.path.splitext(f)[1].lower() in VIDEO_EXT:
                idx.setdefault(f, []).append(Path(dirpath) / f)
    return idx


def place(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() and not dst.exists():
        dst.unlink()  # dangling link from an earlier run
    if mode == "symlink":
        os.symlink(src.resolve(), dst)
    elif mode == "hardlink":
        os.link(src, dst)
    else:
        tmp = dst.with_name(dst.name + ".partial")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)


def main() -> int:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--source", required=True, help=f"One of: {', '.join(SOURCES)}, or 'all'.")
    p.add_argument("--source-dir", type=Path, required=True,
                   help="Directory containing the full (extracted) dataset.")
    p.add_argument("--mode", choices=["symlink", "copy", "hardlink"], default="symlink")
    p.add_argument("--ffmpeg", default="ffmpeg", help="Used only to merge SoccerNet halves.")
    args = p.parse_args()

    source = None if args.source.lower() == "all" else canonical_source(args.source)
    entries = select_entries(args, source)
    src_root = Path(args.source_dir)
    if not src_root.is_dir():
        raise SystemExit(f"--source-dir does not exist: {src_root}")
    log(f"indexing {src_root} ...")
    index = build_index(src_root)
    stats: Counter = Counter()
    missing = []
    missing_audio = []
    for e in entries:
        if e.get("audio_relative_path"):  # AMI: separate meeting audio (headset mix)
            adst = Path(args.videos_root) / e["audio_relative_path"]
            if not exists_nonempty(adst):
                mid = e["source_key"]["meeting_id"]
                cands = [src_root / "audio" / f"{mid}.wav", src_root / "audio" / f"{mid}.Mix-Headset.wav"]
                cands += index.get(f"{mid}.wav", []) + index.get(f"{mid}.Mix-Headset.wav", [])
                afound = next((c for c in cands if c.is_file()), None)
                if afound is None:
                    if mid not in missing_audio:
                        missing_audio.append(mid)
                elif args.dry_run:
                    log(f"[dry-run] {args.mode}: {afound} -> {adst}")
                else:
                    place(afound, adst, args.mode)
                    stats["audio_" + args.mode] += 1
        dst = target_path(args, e)
        if exists_nonempty(dst):
            stats["present"] += 1
            continue
        found = None
        for sub in candidate_subpaths(e):
            cand = src_root / sub
            if cand.is_file():
                found = cand
                break
        if found is None:
            for name in candidate_names(e):
                hits = index.get(name, [])
                if hits:
                    # Prefer a hit whose path ends with the original sub-path (disambiguates duplicates).
                    pref = [h for h in hits for s in candidate_subpaths(e) if str(h).endswith(s)]
                    found = (pref or hits)[0]
                    if len(hits) > 1 and not pref:
                        log(f"  note: {len(hits)} files named {name}; using {found}")
                    break
        if found is None and e["source"] == "SoccerNet":
            gdir = src_root / e["source_key"]["game_path"]
            halves = [gdir / h for h in e["source_key"]["halves"]]
            if all(h.is_file() for h in halves):
                if args.dry_run:
                    log(f"[dry-run] merge halves {gdir} -> {dst}")
                    stats["merge"] += 1
                    continue
                from download_soccernet import merge_halves

                if merge_halves(halves[0], halves[1], dst, args.ffmpeg):
                    stats["merged"] += 1
                else:
                    missing.append(e)
                continue
        if found is None:
            missing.append(e)
            continue
        if args.dry_run:
            log(f"[dry-run] {args.mode}: {found} -> {dst}")
            stats["would_" + args.mode] += 1
            continue
        place(found, dst, args.mode)
        stats[args.mode] += 1
    log(f"selected {len(entries)} videos: {dict(stats)}; not found: {len(missing)}")
    by_src = Counter(e["source"] for e in missing)
    for s, n in by_src.items():
        log(f"  missing from {s}: {n}")
    for e in missing[:30]:
        log(f"    {e['video_id']}  (expected {e['relative_path']})")
    if missing_audio:
        log(f"  missing AMI meeting audio (<meeting>.wav or <meeting>.Mix-Headset.wav): {', '.join(missing_audio)}")
    return 1 if missing or missing_audio else 0


if __name__ == "__main__":
    main_guard(main)
