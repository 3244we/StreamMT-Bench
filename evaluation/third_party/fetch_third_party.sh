#!/usr/bin/env bash
# Clone the two unmodified upstream repositories that some runners import at runtime,
# pinned to fixed commits. Run from anywhere:
#   bash evaluation/third_party/fetch_third_party.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

fetch() {  # fetch <dir> <url> <commit>
  local dir="$HERE/$1" url="$2" commit="$3"
  if [ ! -d "$dir/.git" ]; then
    git clone "$url" "$dir"
  fi
  git -C "$dir" fetch --quiet origin || true
  git -C "$dir" checkout --quiet "$commit"
  echo "$1 @ $(git -C "$dir" rev-parse HEAD)"
}

# Response-G1: response_graph/Scene_Graph.py (Response-G1 runner).
fetch Response-G1 https://github.com/PolyX-Research/Response-G1 5af0abe438155d33aba69ca59f25b8b3ea9b81d7
# VST: VST-SFT/streaming_vlm/livecc_utils/src (VST-7B runner).
fetch VST https://github.com/1ranGuan/VST.git 4197faf1f61d383185c1974b271e258de8f63913
