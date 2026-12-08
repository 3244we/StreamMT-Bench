#!/usr/bin/env python3
"""Download the Prelinger Archives videos used by StreamMT-Bench.

Default: per-file download from the HF dataset davanstrien/prelinger-archives-open
(open-licensed subset of the Prelinger Archives).  With --from-archive-org the
script instead looks up each item on the Internet Archive (archive.org) by its
identifier and downloads its MP4 derivative; the encoding (and therefore the
exact duration/size) may differ slightly from the HF copy.
"""
import json
import urllib.parse
import urllib.request

from common import (add_hf_args, base_parser, hf_per_file_download, http_download, log, main_guard,
                    report_failures, select_entries, split_todo, target_path)

SOURCE = "Prelinger Archives"


def pick_mp4(identifier: str) -> str | None:
    url = f"https://archive.org/metadata/{urllib.parse.quote(identifier)}"
    with urllib.request.urlopen(url, timeout=60) as r:
        meta = json.load(r)
    files = [f for f in meta.get("files", []) if f.get("name", "").lower().endswith(".mp4")]
    if not files:
        return None
    # Prefer the largest MP4 (usually the 512kb/h.264 derivative or the original upload).
    files.sort(key=lambda f: int(f.get("size", 0) or 0), reverse=True)
    name = files[0]["name"]
    return f"https://archive.org/download/{urllib.parse.quote(identifier)}/{urllib.parse.quote(name)}"


def from_archive_org(args) -> int:
    entries = select_entries(args, SOURCE)
    todo, present = split_todo(args, entries)
    log(f"{SOURCE} (archive.org): {len(entries)} selected, {present} present, {len(todo)} to download")
    failed = []
    for e in todo:
        ident = e["source_key"].get("archive_org_identifier")
        if args.dry_run:
            log(f"[dry-run] archive.org item {ident} -> {target_path(args, e)}")
            continue
        try:
            url = pick_mp4(ident)
        except Exception as exc:  # noqa: BLE001
            url = None
            log(f"  metadata lookup failed for {ident}: {exc}")
        if not url or not http_download(url, target_path(args, e)):
            failed.append(e["video_id"])
    return report_failures(SOURCE, failed)


def main() -> int:
    p = base_parser(__doc__.splitlines()[0])
    add_hf_args(p)
    p.add_argument("--from-archive-org", action="store_true",
                   help="Download from archive.org instead of Hugging Face.")
    args = p.parse_args()
    if args.from_archive_org:
        return from_archive_org(args)
    return hf_per_file_download(args, SOURCE, "PrelingerArchives")


if __name__ == "__main__":
    main_guard(main)
