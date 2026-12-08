#!/usr/bin/env python3
"""Download the VideoEval-Pro videos used by StreamMT-Bench.

The HF dataset TIGER-Lab/VideoEval-Pro ships all videos as ONE tar.gz split into
parts (videos/videos_part_XX.tar.gz) that must be concatenated in order.  A split
gzip stream cannot be opened at a random offset, so this script streams the parts
in order: each part is downloaded, fed into a streaming tar reader, and deleted
once consumed (unless --keep-archives).  Only the needed videos are written, and
the stream stops as soon as all of them have been found.  Peak extra disk usage is
about one part.

Options:
  --parts-dir DIR   use parts you already downloaded (videos_part_*.tar.gz) instead
                    of downloading them.
  --from-youtube    fetch the videos whose IDs are YouTube IDs with yt-dlp instead
                    (the MLVU-derived files such as count_*/needle_* have no YouTube ID
                    and still need the HF archive).
"""
from __future__ import annotations

import io
import os
import re
import shutil
import tarfile
from pathlib import Path

from common import (add_archive_args, add_hf_args, add_youtube_args, base_parser, hf_download_file, log,
                    main_guard, report_failures, require_hf, select_entries, split_todo, staging_dir,
                    target_path, youtube_download)

SOURCE = "VideoEval-Pro"
PART_RE = re.compile(r"videos_part_(\d+)\.tar\.gz$")


class ChainedParts(io.RawIOBase):
    """Read-only stream over an ordered list of part files, fetched lazily."""

    def __init__(self, parts: list[str], fetch, cleanup):
        self.parts = parts
        self.fetch = fetch      # part name -> local Path
        self.cleanup = cleanup  # local Path -> None
        self.idx = -1
        self.fh = None
        self.cur = None

    def readable(self) -> bool:
        return True

    def _advance(self) -> bool:
        if self.fh is not None:
            self.fh.close()
            self.cleanup(self.cur)
        self.idx += 1
        if self.idx >= len(self.parts):
            self.fh = None
            return False
        log(f"  part {self.idx + 1}/{len(self.parts)}: {self.parts[self.idx]}")
        self.cur = self.fetch(self.parts[self.idx])
        self.fh = open(self.cur, "rb")
        return True

    def readinto(self, b) -> int:
        while True:
            if self.fh is None and not self._advance():
                return 0
            n = self.fh.readinto(b)
            if n:
                return n
            if not self._advance():
                return 0

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None
        super().close()


def list_parts(args, repo: str, rev: str | None) -> list[str]:
    if args.parts_dir:
        names = [p.name for p in Path(args.parts_dir).iterdir() if PART_RE.search(p.name)]
    else:
        hub = require_hf()
        names = [f for f in hub.HfApi().list_repo_files(repo, repo_type="dataset", revision=rev, token=args.hf_token)
                 if PART_RE.search(f)]
    return sorted(names, key=lambda n: int(PART_RE.search(n).group(1)))


def from_hf(args) -> int:
    entries = select_entries(args, SOURCE)
    todo, present = split_todo(args, entries)
    log(f"{SOURCE}: {len(entries)} videos selected, {present} already present, {len(todo)} to extract")
    if not todo:
        return 0
    sk0 = todo[0]["source_key"]
    repo, rev = sk0["hf_repo"], args.revision or sk0.get("hf_revision")
    wanted = {os.path.basename(e["source_key"]["path_in_archive"]): e for e in todo}
    if args.dry_run:
        src = f"local parts in {args.parts_dir}" if args.parts_dir else f"{repo}@{rev} videos/videos_part_*.tar.gz"
        log(f"[dry-run] stream {src}; extract {len(wanted)} member(s):")
        for name, e in sorted(wanted.items()):
            log(f"            videos_filtered/{name} -> {target_path(args, e)}")
        return 0
    parts = list_parts(args, repo, rev)
    if not parts:
        log("no videos_part_*.tar.gz found")
        return 1
    stage = staging_dir(args, "VideoEval-Pro")

    def fetch(name: str) -> Path:
        if args.parts_dir:
            return Path(args.parts_dir) / name
        return hf_download_file(repo, name, stage, rev, args.hf_token)

    def cleanup(path: Path) -> None:
        if not args.parts_dir and not args.keep_archives and path is not None:
            Path(path).unlink(missing_ok=True)

    stream = io.BufferedReader(ChainedParts(parts, fetch, cleanup), buffer_size=1 << 20)
    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            e = wanted.pop(os.path.basename(member.name), None)
            if e is None:
                continue
            dst = target_path(args, e)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".partial")
            with tar.extractfile(member) as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, length=1 << 20)
            os.replace(tmp, dst)
            log(f"  extracted {member.name} ({len(wanted)} remaining)")
            if not wanted:
                log("  all needed videos found; stopping early")
                break
    stream.close()
    return report_failures(SOURCE, sorted(e["video_id"] for e in wanted.values()))


def main() -> int:
    p = base_parser(__doc__.splitlines()[0])
    add_hf_args(p)
    add_archive_args(p)
    add_youtube_args(p)
    p.add_argument("--parts-dir", type=Path, default=None,
                   help="Directory with already-downloaded videos_part_*.tar.gz files.")
    p.add_argument("--from-youtube", action="store_true",
                   help="Use yt-dlp for videos with a YouTube ID (others are reported as skipped).")
    args = p.parse_args()
    if args.from_youtube:
        entries = select_entries(args, SOURCE)
        yt = [e for e in entries if e["source_key"].get("youtube_id")]
        no_yt = [e["video_id"] for e in entries if not e["source_key"].get("youtube_id")]
        if no_yt:
            log(f"{len(no_yt)} videos have no YouTube ID and need the HF archive: {', '.join(no_yt)}")
        return youtube_download(args, yt, SOURCE)
    return from_hf(args)


if __name__ == "__main__":
    main_guard(main)
