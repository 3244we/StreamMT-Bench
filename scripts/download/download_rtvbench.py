#!/usr/bin/env python3
"""Download the RTV-Bench videos used by StreamMT-Bench (per-file, from the HF dataset xunsh/RTV-Bench)."""
from common import add_hf_args, base_parser, hf_per_file_download, main_guard

SOURCE = "RTV-Bench"


def main() -> int:
    p = base_parser(__doc__.splitlines()[0])
    add_hf_args(p)
    return hf_per_file_download(p.parse_args(), SOURCE, "RTV-Bench")


if __name__ == "__main__":
    main_guard(main)
