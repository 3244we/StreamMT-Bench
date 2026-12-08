#!/usr/bin/env python3
"""Collect scored experiments into result tables (CSV + Markdown).

Reads <scores-dir>/<KEY>/per_dialogue_metrics.jsonl for every experiment and
recomputes R / P / F1 (mean over dialogues of per-dialogue pooled scores) and
RPD (mean over all observed turns), optionally restricted to dialogues whose
video is longer than --min-duration seconds.

Example (run from the package root):
  python evaluation/scoring/aggregate_results.py --scores-dir work/eval/scores \\
      --dataset data/streammt_bench.json --dataset data/streammt_bench_visual_only.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from streammt_eval.jsonio import read_json, read_jsonl  # noqa: E402
from streammt_eval.metrics import summarize  # noqa: E402

# (key, framework, backbone, setting) per table.
MAIN = [
    ("base_uniform_qwen35", "Uniform", "Qwen3.5-9B + ASR", "4K, self / selective"),
    ("base_rekv_qwen35", "ReKV", "Qwen3.5-9B + ASR", "4K, self / selective"),
    ("base_stc_qwen35", "STC-ReKV", "Qwen3.5-9B + ASR", "4K, self / selective"),
    ("base_response_qwen35", "Response-G1", "Qwen3.5-9B + ASR", "4K, self / selective"),
    ("base_streamchat_qwen35", "StreamChat", "Qwen3.5-9B + ASR", "4K, self / selective"),
    ("qwen38_uniform", "Uniform", "Qwen3.8-27B + ASR", "4K, self / selective"),
    ("qwen38_rekv", "ReKV", "Qwen3.8-27B + ASR", "4K, self / selective"),
    ("qwen38_stc", "STC-ReKV", "Qwen3.8-27B + ASR", "4K, self / selective"),
    ("qwen38_response", "Response-G1", "Qwen3.8-27B + ASR", "4K, self / selective"),
    ("qwen38_streamchat", "StreamChat", "Qwen3.8-27B + ASR", "4K, self / selective"),
    ("base_uniform_gemma4", "Uniform", "Gemma4-12B (native audio)", "4K, self / selective"),
    ("base_rekv_gemma4", "ReKV", "Gemma4-12B (native audio)", "4K, self / selective"),
    ("base_stc_gemma4", "STC-ReKV", "Gemma4-12B (native audio)", "4K, self / selective"),
    ("base_response_gemma4", "Response-G1", "Gemma4-12B (native audio)", "4K, self / selective"),
    ("base_streamchat_gemma4", "StreamChat", "Gemma4-12B (native audio)", "4K, self / selective"),
    ("base_streamchat_longva", "StreamChat", "LongVA-7B + ASR", "4K, self / selective"),
    ("base_vst_asr", "VST", "VST-7B + ASR", "4K, self / selective"),
]
CAPACITY = [
    (key, fw, bb, cap)
    for bb, tag in (("Qwen3.5-9B + ASR", "qwen35"), ("Gemma4-12B (native audio)", "gemma4"))
    for fw, stem in (("Uniform", "uniform"), ("StreamChat", "streamchat"))
    for key, cap in ((f"base_{stem}_{tag}", "4K"), (f"len_{stem}_{tag}_8192", "8K"), (f"len_{stem}_{tag}_16384", "16K"))
]
MODALITY = [
    ("base_uniform_qwen35", "Uniform", "Qwen3.5-9B", "vision + ASR"),
    ("modal_uniform_asr_only", "Uniform", "Qwen3.5-9B", "ASR only"),
    ("modal_uniform_visual_only", "Uniform", "Qwen3.5-9B", "vision only"),
    ("modal_uniform_text_only", "Uniform", "Qwen3.5-9B", "dialogue text only"),
    ("base_streamchat_qwen35", "StreamChat", "Qwen3.5-9B", "vision + ASR"),
    ("modal_streamchat_asr_only", "StreamChat", "Qwen3.5-9B", "ASR only"),
    ("modal_streamchat_visual_only", "StreamChat", "Qwen3.5-9B", "vision only"),
]
HISTORY = [
    (key, fw, bb, setting)
    for bb, tag, base in (("Qwen3.5-9B + ASR", "qwen35", {"uniform": "base_uniform_qwen35", "streamchat": "base_streamchat_qwen35"}),
                          ("Qwen3.8-27B + ASR", "qwen38", {"uniform": "qwen38_uniform", "streamchat": "qwen38_streamchat"}))
    for fw, stem in (("Uniform", "uniform"), ("StreamChat", "streamchat"))
    for key, setting in ((base[stem], "self / selective"), (f"{stem}_{tag}_self_none", "self / none"),
                         (f"{stem}_{tag}_gt_selective", "reference / selective"), (f"{stem}_{tag}_none_none", "none / none"))
]
OFFLINE = [
    (key, "Uniform", bb, access)
    for bb, stream_key, offline_key in (("Qwen3.5-9B + ASR", "base_uniform_qwen35", "offline_uniform_qwen35_fullvideo"),
                                        ("Qwen3.8-27B + ASR", "qwen38_uniform", "offline_uniform_qwen38_fullvideo"),
                                        ("Gemma4-12B (native audio)", "base_uniform_gemma4", "offline_uniform_gemma4_fullvideo"))
    for key, access in ((stream_key, "streaming (prefix)"), (offline_key, "offline (full video)"))
]
VISUAL_ONLY = [
    ("nospeech_uniform_qwen35", "Uniform", "Qwen3.5-9B", "visual-only split"),
    ("nospeech_streamchat_qwen35", "StreamChat", "Qwen3.5-9B", "visual-only split"),
]
GROUPS = [("main", "Main results", MAIN), ("context_capacity", "Context capacity", CAPACITY),
          ("modality", "Modality ablation", MODALITY), ("history", "Dialogue-history ablation", HISTORY),
          ("offline", "Streaming vs. offline access", OFFLINE), ("visual_only", "Visual-only split", VISUAL_ONLY)]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores-dir", type=Path, required=True, help="Directory containing one sub-directory per experiment.")
    p.add_argument("--dataset", type=Path, action="append", default=[],
                   help="Benchmark split(s) used for video durations and cohort checks. Repeatable.")
    p.add_argument("--min-duration", type=float, default=None,
                   help="Keep only dialogues whose video_duration (seconds) is strictly greater than this value "
                        "(the released splits contain only videos longer than 1200 s).")
    p.add_argument("--output-prefix", type=Path, default=None,
                   help="Write <prefix>.csv and <prefix>.md (default: <scores-dir>/results_table).")
    return p.parse_args(argv)


def round_pct(value):
    """Display: fraction rounded to 4 decimals, shown in percent."""
    return None if value is None else round(100 * round(value, 4), 2)


def load_experiment(path: Path, durations: dict, min_duration):
    rows = read_jsonl(path / "per_dialogue_metrics.jsonl")
    summary = read_json(path / "summary.json") if (path / "summary.json").exists() else {}
    dropped = 0
    if min_duration is not None:
        kept = []
        for r in rows:
            d = r.get("video_duration", durations.get(r["dataset_id"]))
            if d is None:
                raise ValueError(f"{path.name}: no video_duration for {r['dataset_id']}; pass --dataset")
            if float(d) > min_duration:
                kept.append(r)
        dropped, rows = len(rows) - len(kept), kept
    result = summarize(rows)
    result.update(experiment=path.name, dataset=summary.get("dataset"), dropped_by_duration=dropped)
    return result


def fmt(v, digits=2):
    return "" if v is None else f"{v:.{digits}f}"


def main(argv=None) -> int:
    args = parse_args(argv)
    durations, sizes = {}, {}
    for ds in args.dataset:
        rows = read_json(ds)
        sizes[ds.name] = len(rows)
        for r in rows:
            durations[str(r["id"])] = r.get("video_duration")
    experiments = {}
    for sub in sorted(p for p in args.scores_dir.iterdir() if (p / "per_dialogue_metrics.jsonl").exists()):
        experiments[sub.name] = load_experiment(sub, durations, args.min_duration)
    if not experiments:
        print(f"No scored experiments under {args.scores_dir}", file=sys.stderr)
        return 1

    registered = {k for _, _, rows in GROUPS for k, *_ in rows}
    groups = GROUPS + [("other", "Other experiments", [(k, "", "", "") for k in experiments if k not in registered])]
    table = []
    for gid, title, rows in groups:
        for key, framework, backbone, setting in rows:
            if key not in experiments:
                continue
            e = experiments[key]
            row = {"group": gid, "experiment": key, "framework": framework, "backbone": backbone, "setting": setting,
                   "dataset": e["dataset"], "dialogues": e["num_dialogues"], "turns": e["num_turns"],
                   "complete": e["quality_complete"], "pending_dialogues": e["num_pending_dialogues"],
                   "recall_pct": round_pct(e["recall"]), "precision_pct": round_pct(e["precision"]),
                   "f1_pct": round_pct(e["f1"]), "rpd_sec": None if e["rpd_sec"] is None else round(e["rpd_sec"], 3),
                   "rpd_observed_turns": e["rpd_observed_turns"],
                   "recall": e["recall"], "precision": e["precision"], "f1": e["f1"], "rpd_sec_raw": e["rpd_sec"]}
            if e["dataset"] in sizes and sizes[e["dataset"]] != e["num_dialogues"] + e["dropped_by_duration"]:
                row["complete"] = False  # experiment does not cover the whole split
            table.append(row)

    prefix = args.output_prefix or args.scores_dir / "results_table"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{prefix}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in table for k in r)))
        writer.writeheader()
        writer.writerows(table)

    lines = ["# StreamMT-Bench results", "",
             "R / P / F1 in %, mean over dialogues of per-dialogue pooled scores; RPD in seconds, mean over observed turns."
             + (f" Cohort: videos longer than {args.min_duration:g} s." if args.min_duration is not None else ""), ""]
    for gid, title, _ in groups:
        rows = [r for r in table if r["group"] == gid]
        if not rows:
            continue
        head = ["Experiment", "Framework", "Backbone", "Setting", "Dialogues", "R", "P", "F1", "RPD (s)"]
        lines += [f"## {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for r in rows:
            cells = [f"`{r['experiment']}`" + ("" if r["complete"] else " (incomplete)"), r["framework"], r["backbone"],
                     r["setting"], str(r["dialogues"]), fmt(r["recall_pct"]), fmt(r["precision_pct"]), fmt(r["f1_pct"]),
                     fmt(r["rpd_sec"])]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    Path(f"{prefix}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote {prefix}.csv and {prefix}.md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
