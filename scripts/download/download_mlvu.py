#!/usr/bin/env python3
"""Download the MLVU videos used by StreamMT-Bench (per-file, from the HF dataset MLVU/MVLU).

MLVU is a gated dataset: log in with `huggingface-cli login` and accept the terms on
https://huggingface.co/datasets/MLVU/MVLU before running this script.
"""
from common import add_hf_args, base_parser, hf_per_file_download, main_guard

SOURCE = "MLVU"


def main() -> int:
    p = base_parser(__doc__.splitlines()[0])
    add_hf_args(p)
    return hf_per_file_download(p.parse_args(), SOURCE, "MLVU")


if __name__ == "__main__":
    main_guard(main)
