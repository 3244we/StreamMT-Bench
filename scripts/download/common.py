"""Shared helpers for the StreamMT-Bench video download scripts.

Every script reads ``data/video_manifest.json`` (one entry per video) and writes
videos to ``<videos-root>/<relative_path>``.  Existing files are never
overwritten, and ``--dry-run`` only prints what would be done.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Iterable

PKG_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PKG_ROOT / "data" / "video_manifest.json"
DEFAULT_VIDEOS_ROOT = PKG_ROOT / "videos"
DEFAULT_WORK_DIR = PKG_ROOT / "work"

SOURCES = [
    "Video-MME",
    "MLVU",
    "VideoEval-Pro",
    "RTV-Bench",
    "Video-MMMU",
    "YTSeg",
    "AMI Meeting Corpus",
    "SoccerNet",
    "Prelinger Archives",
]

# Short aliases accepted on the command line (``--source ami`` etc.).
SOURCE_ALIASES = {
    "videomme": "Video-MME",
    "video-mme": "Video-MME",
    "mlvu": "MLVU",
    "videoevalpro": "VideoEval-Pro",
    "videoeval-pro": "VideoEval-Pro",
    "rtvbench": "RTV-Bench",
    "rtv-bench": "RTV-Bench",
    "videommmu": "Video-MMMU",
    "video-mmmu": "Video-MMMU",
    "ytseg": "YTSeg",
    "ami": "AMI Meeting Corpus",
    "ami meeting corpus": "AMI Meeting Corpus",
    "soccernet": "SoccerNet",
    "prelinger": "Prelinger Archives",
    "prelinger archives": "Prelinger Archives",
}


def canonical_source(name: str) -> str:
    if name in SOURCES:
        return name
    key = name.strip().lower()
    if key in SOURCE_ALIASES:
        return SOURCE_ALIASES[key]
    raise SystemExit(f"Unknown source '{name}'. Choose one of: {', '.join(SOURCES)}")


def log(msg: str) -> None:
    print(msg, flush=True)


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--videos-root", type=Path, default=DEFAULT_VIDEOS_ROOT,
                   help="Root directory for the canonical video layout (default: <package>/videos).")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                   help="Path to data/video_manifest.json.")
    p.add_argument("--split", choices=["main", "visual_only", "all"], default="all",
                   help="Only fetch videos used by this split (default: all = union of both splits).")
    p.add_argument("--ids", nargs="*", default=None,
                   help="Optional subset of video IDs (or a path to a text file with one ID per line).")
    p.add_argument("--limit", type=int, default=None, help="Process at most N videos (for testing).")
    p.add_argument("--dry-run", action="store_true", help="Print planned actions without downloading.")
    return p


def load_manifest(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["videos"] if isinstance(data, dict) else data


def _expand_ids(ids: list[str] | None) -> set[str] | None:
    if not ids:
        return None
    out: set[str] = set()
    for item in ids:
        if os.path.isfile(item):
            with open(item, encoding="utf-8") as f:
                out.update(line.strip() for line in f if line.strip())
        else:
            out.add(item)
    return out


def select_entries(args: argparse.Namespace, source: str | None) -> list[dict]:
    entries = load_manifest(args.manifest)
    if source is not None:
        entries = [e for e in entries if e["source"] == source]
    if args.split != "all":
        entries = [e for e in entries if args.split in e["splits"]]
    wanted = _expand_ids(args.ids)
    if wanted is not None:
        entries = [e for e in entries if e["video_id"] in wanted]
    if args.limit is not None:
        entries = entries[: args.limit]
    return entries


def target_path(args: argparse.Namespace, entry: dict) -> Path:
    return Path(args.videos_root) / entry["relative_path"]


def exists_nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def split_todo(args: argparse.Namespace, entries: Iterable[dict]) -> tuple[list[dict], int]:
    """Return (entries still missing, number already present)."""
    todo, present = [], 0
    for e in entries:
        if exists_nonempty(target_path(args, e)):
            present += 1
        else:
            todo.append(e)
    return todo, present


def move_into_place(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    shutil.move(str(src), str(tmp))
    os.replace(tmp, dst)


def http_download(url: str, dst: Path, dry_run: bool = False, timeout: int = 600) -> bool:
    """Download ``url`` to ``dst`` atomically (via ``dst.partial``)."""
    if dry_run:
        log(f"[dry-run] GET {url} -> {dst}")
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    req = urllib.request.Request(url, headers={"User-Agent": "streammt-bench-downloader"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
        os.replace(tmp, dst)
        return True
    except Exception as exc:  # noqa: BLE001
        log(f"  failed: {url} ({exc})")
        if tmp.exists():
            tmp.unlink()
        return False


def require_hf():
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        raise SystemExit("huggingface_hub is required: pip install -U huggingface_hub")
    return huggingface_hub


def hf_download_file(repo_id: str, filename: str, staging: Path, revision: str | None,
                     token: str | None = None) -> Path:
    """Download one file from a HF dataset repo into ``staging`` and return its local path."""
    hub = require_hf()
    local = hub.hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset",
                                revision=revision, local_dir=str(staging), token=token)
    return Path(local)


def add_hf_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--revision", default=None,
                   help="HF dataset revision. Default: the commit recorded in the manifest "
                        "(the snapshot used to build the benchmark). Use 'main' for the latest.")
    p.add_argument("--hf-token", default=None,
                   help="HF access token (default: HF_TOKEN env var or `huggingface-cli login`).")
    p.add_argument("--staging-dir", type=Path, default=None,
                   help="Scratch directory for raw downloads (default: <videos-root>/_staging/<source>).")


def staging_dir(args: argparse.Namespace, name: str) -> Path:
    d = getattr(args, "staging_dir", None) or Path(args.videos_root) / "_staging" / name
    return Path(d)


def hf_per_file_download(args: argparse.Namespace, source: str, staging_name: str) -> int:
    """Download sources whose HF repo exposes one file per video (``source_key.path_in_repo``)."""
    entries = select_entries(args, source)
    todo, present = split_todo(args, entries)
    log(f"{source}: {len(entries)} videos selected, {present} already present, {len(todo)} to download")
    stage = staging_dir(args, staging_name)
    failed = []
    for i, e in enumerate(todo, 1):
        sk = e["source_key"]
        rev = args.revision or sk.get("hf_revision")
        dst = target_path(args, e)
        if args.dry_run:
            log(f"[dry-run] hf_hub_download({sk['hf_repo']}, {sk['path_in_repo']}, revision={rev}) -> {dst}")
            continue
        log(f"[{i}/{len(todo)}] {sk['path_in_repo']}")
        try:
            local = hf_download_file(sk["hf_repo"], sk["path_in_repo"], stage, rev, args.hf_token)
            move_into_place(local, dst)
        except Exception as exc:  # noqa: BLE001
            log(f"  failed: {e['video_id']} ({exc})")
            failed.append(e["video_id"])
    return report_failures(source, failed)


def report_failures(source: str, failed: list[str]) -> int:
    if failed:
        log(f"{source}: {len(failed)} videos failed: {', '.join(failed[:20])}{' ...' if len(failed) > 20 else ''}")
        return 1
    log(f"{source}: done")
    return 0


# ---------------------------------------------------------------- archives

def extract_zip_members(zip_path: Path, wanted: dict[str, Path]) -> set[str]:
    """Extract ``{member_name: destination}`` from a zip; return the members that were found."""
    import zipfile

    found = set()
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        by_base = {}
        for n in names:
            if not n.startswith("__MACOSX/") and not n.endswith("/"):
                by_base.setdefault(os.path.basename(n), n)
        for member, dst in wanted.items():
            name = member if member in names else by_base.get(os.path.basename(member))
            if name is None:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".partial")
            with zf.open(name) as src, open(tmp, "wb") as out:
                shutil.copyfileobj(src, out, length=1 << 20)
            os.replace(tmp, dst)
            found.add(member)
    return found


def hf_zip_archive_download(args: argparse.Namespace, source: str, staging_name: str) -> int:
    """Sources whose HF repo ships zip archives (``source_key.archive`` / ``path_in_archive``).

    Only the archives that contain at least one missing video are downloaded; each archive is
    deleted after the needed members are extracted unless ``--keep-archives`` is given.
    """
    entries = select_entries(args, source)
    todo, present = split_todo(args, entries)
    groups: dict[str, list[dict]] = {}
    for e in todo:
        groups.setdefault(e["source_key"]["archive"], []).append(e)
    log(f"{source}: {len(entries)} videos selected, {present} already present, {len(todo)} to fetch "
        f"from {len(groups)} archive(s)")
    stage = staging_dir(args, staging_name)
    failed = []
    for k, (archive, items) in enumerate(sorted(groups.items()), 1):
        repo = items[0]["source_key"]["hf_repo"]
        rev = args.revision or items[0]["source_key"].get("hf_revision")
        if args.dry_run:
            log(f"[dry-run] hf_hub_download({repo}, {archive}, revision={rev}) and extract {len(items)} video(s):")
            for e in items:
                log(f"            {e['source_key']['path_in_archive']} -> {target_path(args, e)}")
            continue
        log(f"[{k}/{len(groups)}] {archive}: {len(items)} video(s)")
        try:
            local = hf_download_file(repo, archive, stage, rev, args.hf_token)
        except Exception as exc:  # noqa: BLE001
            log(f"  failed to download {archive}: {exc}")
            failed += [e["video_id"] for e in items]
            continue
        wanted = {e["source_key"]["path_in_archive"]: target_path(args, e) for e in items}
        found = extract_zip_members(local, wanted)
        failed += [e["video_id"] for e in items if e["source_key"]["path_in_archive"] not in found]
        if not args.keep_archives:
            local.unlink(missing_ok=True)
    return report_failures(source, failed)


def add_archive_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--keep-archives", action="store_true",
                   help="Keep downloaded archives in the staging directory (default: delete after extraction).")


# ---------------------------------------------------------------- YouTube

def add_youtube_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cookies", type=Path, default=None,
                   help="Netscape-format cookies file for yt-dlp (your own; never share it).")
    p.add_argument("--cookies-from-browser", default=None,
                   help="Let yt-dlp read cookies from a local browser profile, e.g. 'firefox' or 'chrome'.")
    p.add_argument("--format", default="best[ext=mp4]/bv*[ext=mp4]+ba[ext=m4a]/b",
                   help="yt-dlp format selector (default prefers a single progressive MP4, as used originally).")
    p.add_argument("--sleep", type=float, default=2.0, help="Seconds to sleep between YouTube requests.")
    p.add_argument("--yt-dlp", dest="yt_dlp", default="yt-dlp", help="yt-dlp executable.")


def youtube_download(args: argparse.Namespace, entries: list[dict], source: str) -> int:
    import time

    if not args.dry_run and shutil.which(args.yt_dlp) is None:
        raise SystemExit("yt-dlp not found: pip install -U yt-dlp (ffmpeg is also recommended)")
    todo, present = split_todo(args, entries)
    log(f"{source} (YouTube): {len(entries)} videos selected, {present} already present, {len(todo)} to download")
    failed = []
    for i, e in enumerate(todo, 1):
        yid = e["source_key"]["youtube_id"]
        dst = target_path(args, e)
        cmd = [args.yt_dlp, "-f", args.format, "--merge-output-format", "mp4", "--no-playlist",
               "--retries", "3", "--no-part", "-o", str(dst.with_name(dst.stem + ".ytdl.%(ext)s"))]
        if args.cookies:
            cmd += ["--cookies", str(args.cookies)]
        if args.cookies_from_browser:
            cmd += ["--cookies-from-browser", args.cookies_from_browser]
        cmd.append(f"https://www.youtube.com/watch?v={yid}")
        if args.dry_run:
            log("[dry-run] " + " ".join(c if " " not in c else repr(c) for c in cmd))
            continue
        log(f"[{i}/{len(todo)}] {yid}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(cmd, capture_output=True, text=True)
        produced = sorted(dst.parent.glob(dst.stem + ".ytdl.*"))
        produced = [p for p in produced if p.suffix in (".mp4", ".mkv", ".webm") and p.stat().st_size > 0]
        if res.returncode == 0 and produced:
            out = produced[0]
            if out.suffix != dst.suffix:
                log(f"  note: yt-dlp produced a {out.suffix} file; it is stored as {dst.name} (players/ffprobe "
                    f"detect the real container, or remux with ffmpeg -c copy)")
            os.replace(out, dst)
        else:
            tail = (res.stderr or "").strip().splitlines()[-1:] or ["unknown error"]
            log(f"  failed: {yid} ({tail[0]})")
            failed.append(e["video_id"])
            for p in dst.parent.glob(dst.stem + ".ytdl.*"):
                p.unlink()
        time.sleep(args.sleep)
    return report_failures(source, failed)


def ffprobe_duration(path: Path, ffprobe: str = "ffprobe") -> float | None:
    try:
        out = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration", "-of",
                              "default=noprint_wrappers=1:nokey=1", str(path)],
                             capture_output=True, text=True, timeout=300)
        return float(out.stdout.strip())
    except Exception:  # noqa: BLE001
        return None


def main_guard(fn) -> None:
    try:
        sys.exit(fn())
    except KeyboardInterrupt:
        log("interrupted")
        sys.exit(130)
