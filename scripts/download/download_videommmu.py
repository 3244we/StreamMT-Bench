#!/usr/bin/env python3
"""Download the Video-MMMU videos used by StreamMT-Bench.

The HF dataset lmms-lab/VideoMMMU (gated: accept the terms on the dataset page and
log in with `huggingface-cli login`) ships one zip per discipline (Medicine.zip,
Engineering.zip, ...).  Only the zips that contain needed videos are downloaded and
only the needed files are extracted.
"""
from common import add_archive_args, add_hf_args, base_parser, hf_zip_archive_download, main_guard

SOURCE = "Video-MMMU"


def main() -> int:
    p = base_parser(__doc__.splitlines()[0])
    add_hf_args(p)
    add_archive_args(p)
    return hf_zip_archive_download(p.parse_args(), SOURCE, "VideoMMMU")


if __name__ == "__main__":
    main_guard(main)
