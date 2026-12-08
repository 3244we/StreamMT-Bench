#!/usr/bin/env bash
# Download every video needed by StreamMT-Bench (main + visual-only splits),
# then build work/video_map.json and verify durations.
#
# Usage:
#   bash scripts/download/download_all.sh [--videos-root DIR] [--split main|visual_only|all] [--dry-run]
#
# Environment variables (all optional):
#   YT_COOKIES               Netscape cookies file passed to yt-dlp (your own account; never share it)
#   YT_COOKIES_FROM_BROWSER  e.g. "firefox": let yt-dlp read cookies from a local browser instead
#   HF_TOKEN                 Hugging Face token (or run `huggingface-cli login` beforehand)
#   SOCCERNET_PASSWORD       SoccerNet NDA password (SoccerNet is skipped if unset)
#   SOURCES                  space-separated subset, e.g. "ytseg mlvu ami" (default: all nine)
#   CONTINUE_ON_ERROR=1      keep going when one source fails (default: 1)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
COMMON_ARGS=("$@")
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"
SOURCES="${SOURCES:-videomme mlvu videoevalpro rtvbench videommmu ytseg ami soccernet prelinger}"

YT_ARGS=()
if [[ -n "${YT_COOKIES:-}" ]]; then YT_ARGS+=(--cookies "$YT_COOKIES"); fi
if [[ -n "${YT_COOKIES_FROM_BROWSER:-}" ]]; then YT_ARGS+=(--cookies-from-browser "$YT_COOKIES_FROM_BROWSER"); fi

declare -a FAILED=()
run() {
  local name="$1"; shift
  echo "=================== ${name} ==================="
  if ! "$PY" "$@"; then
    FAILED+=("$name")
    if [[ "$CONTINUE_ON_ERROR" != "1" ]]; then echo "aborting after ${name} failed"; exit 1; fi
  fi
}

for s in $SOURCES; do
  case "$s" in
    videomme)     run Video-MME          "$HERE/download_videomme.py"     "${COMMON_ARGS[@]}" ;;
    mlvu)         run MLVU               "$HERE/download_mlvu.py"         "${COMMON_ARGS[@]}" ;;
    videoevalpro) run VideoEval-Pro      "$HERE/download_videoevalpro.py" "${COMMON_ARGS[@]}" ;;
    rtvbench)     run RTV-Bench          "$HERE/download_rtvbench.py"     "${COMMON_ARGS[@]}" ;;
    videommmu)    run Video-MMMU         "$HERE/download_videommmu.py"    "${COMMON_ARGS[@]}" ;;
    ytseg)        run YTSeg              "$HERE/download_ytseg.py"        "${COMMON_ARGS[@]}" "${YT_ARGS[@]}" ;;
    ami)          run "AMI Meeting Corpus" "$HERE/download_ami.py"        "${COMMON_ARGS[@]}" ;;
    prelinger)    run "Prelinger Archives" "$HERE/download_prelinger.py"  "${COMMON_ARGS[@]}" ;;
    soccernet)
      if [[ -n "${SOCCERNET_PASSWORD:-}" ]]; then
        run SoccerNet "$HERE/download_soccernet.py" "${COMMON_ARGS[@]}"
      else
        echo "=================== SoccerNet ==================="
        echo "SOCCERNET_PASSWORD not set: skipping SoccerNet (see DATASETS.md, NDA required)."
        FAILED+=("SoccerNet (skipped)")
      fi ;;
    *) echo "unknown source key: $s"; FAILED+=("$s") ;;
  esac
done

echo "=================== video map + verification ==================="
"$PY" "$HERE/build_video_map.py" "${COMMON_ARGS[@]}"
"$PY" "$HERE/verify_videos.py" "${COMMON_ARGS[@]}" || true

if (( ${#FAILED[@]} )); then
  echo "Sources with failures or skipped: ${FAILED[*]}"
  echo "Re-run this script to retry; existing files are skipped."
  exit 1
fi
echo "All sources finished."
