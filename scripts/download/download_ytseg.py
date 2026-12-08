#!/usr/bin/env python3
"""Download the YTSeg videos used by StreamMT-Bench from YouTube with yt-dlp.

YTSeg (retkowski/ytseg on Hugging Face) only distributes transcripts and video IDs,
so the videos themselves must be fetched from YouTube.  Some videos may have
become unavailable; see DATASETS.md ("Missing YouTube videos").

Example:
    python scripts/download/download_ytseg.py --cookies /path/to/your_cookies.txt
"""
from common import add_youtube_args, base_parser, main_guard, select_entries, youtube_download

SOURCE = "YTSeg"


def main() -> int:
    p = base_parser(__doc__.splitlines()[0])
    add_youtube_args(p)
    args = p.parse_args()
    return youtube_download(args, select_entries(args, SOURCE), SOURCE)


if __name__ == "__main__":
    main_guard(main)
