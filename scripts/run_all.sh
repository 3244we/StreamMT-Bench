#!/usr/bin/env bash
# End-to-end StreamMT-Bench pipeline: videos -> ASR -> (optional) dataset construction
# -> inference for every experiment -> atomic-fact scoring -> result tables.
#
# Run from anywhere; paths are resolved relative to the package root.
#
# Usage:
#   bash scripts/run_all.sh                       # all default stages
#   STAGES="score aggregate" bash scripts/run_all.sh
#   EXPERIMENTS="base_uniform_qwen35 base_streamchat_qwen35" bash scripts/run_all.sh
#
# Stages (run in this order; pick a subset with STAGES):
#   download   download the videos used by both splits, build work/video_map.json, verify durations
#   asr        Whisper-turbo transcripts -> work/asr/<video_id>_transcription.json
#   construct  rebuild the dialogues from scratch (main and visual-only variants); optional,
#              not needed to evaluate on the benchmark files in data/
#   gtcache    copy the released reference atomic facts into work/eval/ (skips GT decomposition)
#   infer      run every experiment in evaluation/configs/ (or $EXPERIMENTS)
#   score      atomic-fact recall / precision / F1 and RPD per experiment
#   aggregate  collect all scored experiments into CSV / Markdown tables
#
# Environment variables (all optional):
#   STAGES        default: "download asr gtcache infer score aggregate" (add "construct" to rebuild the data)
#   EXPERIMENTS   space-separated experiment keys (default: all keys in evaluation/configs/)
#   VIDEOS_ROOT   default: <package>/videos
#   WORK          default: <package>/work
#   GPUS          GPUs for construction / inference, e.g. "0,1,2,3" (default: "0")
#   PYTHON        interpreter for download / ASR / construction / scoring (default: python3)
#   INFER_PYTHON  interpreter that launches inference (default: $PYTHON)
#   STREAMMT_PYTHON_QWEN / STREAMMT_PYTHON_GEMMA / STREAMMT_PYTHON_LONGVA
#                 interpreter of each inference environment; every experiment runs in the one named by
#                 its config's env_profile (default: INFER_PYTHON). See evaluation/README_inference.md.
#   JUDGE_MODEL   atomic-fact judge (default: Qwen/Qwen3.5-9B)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAGES="${STAGES:-download asr gtcache infer score aggregate}"
VIDEOS_ROOT="${VIDEOS_ROOT:-$ROOT/videos}"
WORK="${WORK:-$ROOT/work}"
GPUS="${GPUS:-0}"
PYTHON="${PYTHON:-python3}"
INFER_PYTHON="${INFER_PYTHON:-$PYTHON}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen3.5-9B}"
VIDEO_MAP="$WORK/video_map.json"
ASR_DIR="$WORK/asr"

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

if [[ -z "${EXPERIMENTS:-}" ]]; then
  EXPERIMENTS="$(ls evaluation/configs/*.json | xargs -n1 basename | sed 's/\.json$//' | tr '\n' ' ')"
fi

# Benchmark split used by an experiment (main -> data/streammt_bench.json, visual_only -> ..._visual_only.json).
split_file() {
  "$PYTHON" - "$1" <<'EOF'
import json, sys
cfg = json.load(open(f"evaluation/configs/{sys.argv[1]}.json"))
split = cfg.get("dataset_split", "main")
print("data/streammt_bench_visual_only.json" if split == "visual_only" else "data/streammt_bench.json")
EOF
}

mkdir -p "$WORK"

if has_stage download; then
  echo "### [download] videos -> $VIDEOS_ROOT"
  bash scripts/download/download_all.sh --videos-root "$VIDEOS_ROOT" --split all
  "$PYTHON" scripts/download/build_video_map.py --videos-root "$VIDEOS_ROOT" --split all --output "$VIDEO_MAP"
  "$PYTHON" scripts/download/verify_videos.py --videos-root "$VIDEOS_ROOT" --split all --video-map "$VIDEO_MAP"
fi

if has_stage asr; then
  echo "### [asr] Whisper turbo -> $ASR_DIR"
  "$PYTHON" construction/run_asr.py --video-map "$VIDEO_MAP" --asr-dir "$ASR_DIR" --model turbo
fi

if has_stage construct; then
  echo "### [construct] main variant -> $WORK/construction"
  "$PYTHON" construction/run_construction.py --video-map "$VIDEO_MAP" --asr-dir "$ASR_DIR" \
      --work-dir "$WORK/construction" --gpus "$GPUS" --duration-filter
  echo "### [construct] visual-only variant -> $WORK/construction_visual_only"
  "$PYTHON" construction/run_construction.py --video-map "$VIDEO_MAP" --asr-dir "$ASR_DIR" \
      --work-dir "$WORK/construction_visual_only" --gpus "$GPUS" --visual-only
fi

if has_stage gtcache; then
  echo "### [gtcache] released reference atomic facts -> $WORK/eval/"
  mkdir -p "$WORK/eval"
  for f in data/gt_atomic_facts/gt_atomic_facts_*.jsonl; do
    [[ -e "$WORK/eval/$(basename "$f")" ]] || cp "$f" "$WORK/eval/"
  done
fi

if has_stage infer; then
  # Response-G1 and VST runners import upstream code that is fetched at pinned commits.
  needs_third_party=0
  for key in $EXPERIMENTS; do
    grep -qE '"runner": *"(response_g1|vst)"' "evaluation/configs/$key.json" && needs_third_party=1
  done
  if [[ $needs_third_party == 1 ]]; then
    echo "### [infer] fetching third-party code"
    bash evaluation/third_party/fetch_third_party.sh
  fi
  for key in $EXPERIMENTS; do
    echo "### [infer] $key"
    "$INFER_PYTHON" evaluation/run_inference.py --experiment "$key" \
        --dataset "$(split_file "$key")" --video-map "$VIDEO_MAP" --asr-dir "$ASR_DIR" \
        --ami-audio-root "$VIDEOS_ROOT/AMI_Corpus/audio" --gpus "$GPUS" \
        --output-dir "$WORK/eval/predictions/$key"
  done
fi

if has_stage score; then
  for key in $EXPERIMENTS; do
    ds="$(split_file "$key")"
    echo "### [score] $key ($ds)"
    "$PYTHON" evaluation/scoring/run_scoring.py --stage all --experiment "$key" \
        --dataset "$ds" --judge-model "$JUDGE_MODEL" \
        --gt-cache "$WORK/eval/gt_atomic_facts_$(basename "$ds" .json).jsonl" \
        --predictions "$WORK/eval/predictions/$key/predictions.jsonl" \
        --output-dir "$WORK/eval/scores/$key"
  done
fi

if has_stage aggregate; then
  echo "### [aggregate] tables -> $WORK/eval/"
  "$PYTHON" evaluation/scoring/aggregate_results.py --scores-dir "$WORK/eval/scores" \
      --dataset data/streammt_bench.json --dataset data/streammt_bench_visual_only.json \
      --output-prefix "$WORK/eval/results"
fi

echo "Done. Stages: $STAGES"
