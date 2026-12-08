#!/usr/bin/env python3
"""Download the SoccerNet full matches used by StreamMT-Bench and merge the two halves.

SoccerNet videos are released under an NDA.  Request access at
https://www.soccer-net.org/data (fill in the NDA form) to receive a password, then:

    pip install SoccerNet
    export SOCCERNET_PASSWORD=...   # your own password; never commit it
    python scripts/download/download_soccernet.py

For every needed game, the halves 1_224p.mkv and 2_224p.mkv are downloaded into
--raw-dir (<league>/<season>/<game>/), concatenated with ffmpeg (concat demuxer,
stream copy, no re-encoding) into SoccerNet/<league>/<season>/<game>.mkv.  Halves
downloaded by this script are deleted after merging unless --keep-halves is given;
halves that already existed are never deleted.

If you already have the 224p halves (e.g. from the official
SoccerNetDownloader.downloadGames), pass --raw-dir <that dir> --merge-only.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from common import (base_parser, log, main_guard, report_failures, select_entries, split_todo, staging_dir,
                    target_path)

SOURCE = "SoccerNet"
SPLITS = ["train", "valid", "test", "challenge"]


def merge_halves(half1: Path, half2: Path, output: Path, ffmpeg: str = "ffmpeg", reencode: bool = False) -> bool:
    """Concatenate two halves into one file (stream copy by default, as in the original pipeline)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    lst = output.with_name(output.stem + ".concat.txt")

    def q(p: Path) -> str:
        return str(p.resolve()).replace("'", "'\\''")

    lst.write_text(f"file '{q(half1)}'\nfile '{q(half2)}'\n", encoding="utf-8")
    tmp = output.with_name(output.stem + ".partial" + output.suffix)
    codec = ["-c:v", "libx264", "-c:a", "aac"] if reencode else ["-c", "copy"]
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
           *codec, "-y", str(tmp)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not tmp.exists():
            log(f"  ffmpeg failed for {output.name}: {res.stderr.strip()[-300:]}")
            tmp.unlink(missing_ok=True)
            return False
        os.replace(tmp, output)
        return True
    finally:
        lst.unlink(missing_ok=True)


def game_splits() -> dict[str, str]:
    from SoccerNet.utils import getListGames  # type: ignore

    out = {}
    for spl in SPLITS:
        try:
            for g in getListGames(spl):
                out.setdefault(g, spl)
        except Exception:  # noqa: BLE001
            continue
    return out


def main() -> int:
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--raw-dir", type=Path, default=None,
                   help="Where the per-half files are stored (default: <videos-root>/_staging/SoccerNet).")
    p.add_argument("--password", default=os.environ.get("SOCCERNET_PASSWORD"),
                   help="SoccerNet NDA password (default: $SOCCERNET_PASSWORD).")
    p.add_argument("--merge-only", action="store_true", help="Do not download; only merge existing halves.")
    p.add_argument("--keep-halves", action="store_true", help="Keep the per-half files after merging.")
    p.add_argument("--reencode", action="store_true",
                   help="Re-encode with libx264/aac instead of stream copy (only if copy-concat fails).")
    p.add_argument("--ffmpeg", default="ffmpeg")
    args = p.parse_args()

    raw = Path(args.raw_dir) if args.raw_dir else staging_dir(args, "SoccerNet")
    entries = select_entries(args, SOURCE)
    todo, present = split_todo(args, entries)
    log(f"{SOURCE}: {len(entries)} matches selected, {present} already merged, {len(todo)} to process")
    if not todo:
        return 0
    if not args.dry_run and shutil.which(args.ffmpeg) is None:
        raise SystemExit("ffmpeg not found (needed to merge the two halves)")

    downloader, splits = None, {}
    need_download = [e for e in todo
                     if not all((raw / e["source_key"]["game_path"] / h).is_file() for h in e["source_key"]["halves"])]
    if need_download and not args.merge_only and not args.dry_run:
        try:
            from SoccerNet.Downloader import SoccerNetDownloader  # type: ignore
        except ImportError:
            raise SystemExit("pip install SoccerNet  (needed to download the halves)")
        if not args.password:
            raise SystemExit("SoccerNet videos need the NDA password: set SOCCERNET_PASSWORD or pass --password")
        downloader = SoccerNetDownloader(LocalDirectory=str(raw))
        downloader.password = args.password
        splits = game_splits()

    failed = []
    for i, e in enumerate(todo, 1):
        sk = e["source_key"]
        gdir = raw / sk["game_path"]
        halves = [gdir / h for h in sk["halves"]]
        dst = target_path(args, e)
        if args.dry_run:
            action = "merge" if all(h.is_file() for h in halves) else "download halves + merge"
            log(f"[dry-run] {action}: {sk['game_path']} -> {dst}")
            continue
        log(f"[{i}/{len(todo)}] {sk['game_path']}")
        downloaded_now = False
        if not all(h.is_file() for h in halves):
            downloaded_now = True
            if downloader is None:
                log("  halves missing and downloading disabled (--merge-only)")
                failed.append(e["video_id"])
                continue
            spl = splits.get(sk["game_path"], "train")
            try:
                downloader.downloadGame(game=sk["game_path"], files=list(sk["halves"]), spl=spl)
            except TypeError:
                downloader.downloadGame(sk["game_path"], files=list(sk["halves"]))
            except Exception as exc:  # noqa: BLE001
                log(f"  download failed: {exc}")
        if not all(h.is_file() and h.stat().st_size > 0 for h in halves):
            failed.append(e["video_id"])
            continue
        if merge_halves(halves[0], halves[1], dst, args.ffmpeg, args.reencode):
            if downloaded_now and not args.keep_halves:
                for h in halves:
                    h.unlink(missing_ok=True)
        else:
            failed.append(e["video_id"])
    return report_failures(SOURCE, failed)


if __name__ == "__main__":
    main_guard(main)
