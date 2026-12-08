#!/usr/bin/env python3
"""Download the Video-MME videos used by StreamMT-Bench.

Default: from the HF dataset lmms-lab/Video-MME, which ships the videos in 20 zip
chunks (videos_chunked_XX.zip, about 5 GB each).  The manifest records which chunk
holds each video; only chunks containing a missing video are downloaded, the needed
files are extracted, and each chunk is deleted afterwards (unless --keep-archives).
Note: the 107 StreamMT-Bench Video-MME videos are spread over all 20 chunks.

Alternative: --from-youtube fetches the same YouTube IDs with yt-dlp (lower disk
usage, but some videos may be unavailable and encodings differ from the HF copy).
"""
from common import (add_archive_args, add_hf_args, add_youtube_args, base_parser, hf_zip_archive_download,
                    main_guard, select_entries, youtube_download)

SOURCE = "Video-MME"


def main() -> int:
    p = base_parser(__doc__.splitlines()[0])
    add_hf_args(p)
    add_archive_args(p)
    add_youtube_args(p)
    p.add_argument("--from-youtube", action="store_true", help="Use yt-dlp instead of the HF zip chunks.")
    args = p.parse_args()
    if args.from_youtube:
        return youtube_download(args, select_entries(args, SOURCE), SOURCE)
    return hf_zip_archive_download(args, SOURCE, "Video-MME")


if __name__ == "__main__":
    main_guard(main)
