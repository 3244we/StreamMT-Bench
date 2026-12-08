#!/usr/bin/env python3
"""Score one StreamMT-Bench experiment with atomic-fact recall / precision / F1 and RPD.

Stages (``--stage``):
  gt     decompose the reference answers of the split into atomic facts
         (cached in --gt-cache and reused by every experiment of the split)
  judge  gt + decompose the model answers + bidirectional entailment
  score  aggregate cached records only (no model is loaded)
  all    judge, then score (default)

Example (run from the package root):
  python evaluation/scoring/run_scoring.py \\
      --experiment base_streamchat_qwen35 \\
      --dataset data/streammt_bench.json \\
      --predictions work/eval/predictions/base_streamchat_qwen35/predictions.jsonl \\
      --output-dir work/eval/scores/base_streamchat_qwen35
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from streammt_eval import DECOMPOSE_PROMPT_PATH, DEFAULT_JUDGE_MODEL, ENTAIL_PROMPT_PATH  # noqa: E402
from streammt_eval.cache import VERSION, select_facts  # noqa: E402
from streammt_eval.jsonio import read_with_shards, sha256_file, shard_path, write_json, write_jsonl  # noqa: E402
from streammt_eval.metrics import score  # noqa: E402
from streammt_eval.pipeline import LOG, decompose, entail, is_model_failure_zero, text_sha256  # noqa: E402
from streammt_eval.samples import build_samples, load_dataset, load_predictions, load_terminal_failures  # noqa: E402

FILES = {
    "pred": "pred_atomic_facts.jsonl",
    "recall": "recall_entailment_judgments.jsonl",
    "precision": "precision_entailment_judgments.jsonl",
}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", default=None,
                   help="Experiment key recorded in summary.json (default: name of --output-dir).")
    p.add_argument("--dataset", required=True, type=Path, help="Benchmark split, e.g. data/streammt_bench.json")
    p.add_argument("--predictions", type=Path, help="predictions.jsonl written by the inference runner "
                   "(required unless --stage gt).")
    p.add_argument("--output-dir", type=Path, help="Where intermediate records and results are written "
                   "(required unless --stage gt).")
    p.add_argument("--gt-cache", type=Path, default=None,
                   help="Shared reference-fact cache for the split. Default: <output-dir>/../../"
                        "gt_atomic_facts_<dataset stem>.jsonl (i.e. work/eval/gt_atomic_facts_streammt_bench.jsonl).")
    p.add_argument("--skipped", type=Path, action="append", default=None,
                   help="Runner skipped.json listing dialogues abandoned after repeated empty answers "
                        "(default: skipped.json next to --predictions, if present). Repeatable.")
    p.add_argument("--stage", choices=("all", "gt", "judge", "score"), default="all")
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="HF model id or local path (default: Qwen/Qwen3.5-9B).")
    p.add_argument("--device-map", default="auto", help='e.g. "auto" or "cuda:0".')
    p.add_argument("--local-files-only", action="store_true", help="Do not contact the Hugging Face Hub.")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default).")
    p.add_argument("--decompose-prompt", type=Path, default=DECOMPOSE_PROMPT_PATH)
    p.add_argument("--entail-prompt", type=Path, default=ENTAIL_PROMPT_PATH)
    p.add_argument("--max-passes", type=int, default=3, help="Retry passes over failed judge calls.")
    p.add_argument("--num-shards", type=int, default=1, help="Split judge work across N processes (one GPU each).")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--allow-text-mismatch", action="store_true",
                   help="Do not fail when the question/reference text in predictions differs from the benchmark.")
    args = p.parse_args(argv)
    if args.stage != "gt" and (args.predictions is None or args.output_dir is None):
        p.error("--predictions and --output-dir are required unless --stage gt")
    if args.experiment is None:
        args.experiment = args.output_dir.name if args.output_dir else "gt"
    if args.gt_cache is None:
        if args.output_dir is None:
            p.error("--gt-cache is required with --stage gt when --output-dir is not given")
        args.gt_cache = args.output_dir.parent.parent / f"gt_atomic_facts_{args.dataset.stem}.jsonl"
    if not 0 <= args.shard_index < max(1, args.num_shards):
        p.error("--shard-index must be in [0, --num-shards)")
    return args


def setup_logging(log_path: Path | None) -> None:
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handlers = [logging.StreamHandler()]
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    for h in handlers:
        h.setFormatter(fmt)
        LOG.addHandler(h)


def shard_rows(rows, args):
    """Shard work by dialogue so every process gets whole dialogues."""
    if args.num_shards <= 1:
        return rows
    order = {did: i for i, did in enumerate(dict.fromkeys(r["dataset_id"] for r in rows))}
    return [r for r in rows if order[r["dataset_id"]] % args.num_shards == args.shard_index]


def build_judge(args):
    from streammt_eval.judge import GenerationConfig, LocalChatModel

    LOG.info("Loading judge model %s", args.judge_model)
    model = LocalChatModel(args.judge_model, device_map=args.device_map, local_files_only=args.local_files_only,
                           generation=GenerationConfig(max_new_tokens=args.max_new_tokens, temperature=args.temperature))
    return model.generate


def main(argv=None) -> int:
    args = parse_args(argv)
    sharded = args.num_shards > 1
    log_dir = args.output_dir / "logs" if args.output_dir else args.gt_cache.parent / "logs"
    setup_logging(log_dir / (f"scoring_{args.stage}" + (f"_shard{args.shard_index}" if sharded else "") + ".log"))

    dataset = load_dataset(args.dataset)
    decompose_prompt = args.decompose_prompt.read_text(encoding="utf-8")
    entail_prompt = args.entail_prompt.read_text(encoding="utf-8")
    from streammt_eval.samples import dataset_turns

    expected = dataset_turns(dataset)
    LOG.info("Benchmark %s: %d dialogues, %d turns", args.dataset, len(dataset), len(expected))

    if args.stage == "gt":
        generate = build_judge(args)
        decompose(generate, shard_rows(expected, args), answer_field="ground_truth", cache_path=args.gt_cache,
                  write_path=shard_path(args.gt_cache, args.shard_index, args.num_shards),
                  prompt_template=decompose_prompt, max_passes=args.max_passes)
        return 0

    predictions = load_predictions(args.predictions)
    expected, samples, outputs, input_audit = build_samples(dataset, predictions, strict=not args.allow_text_mismatch)
    LOG.info("Predictions %s: %d of %d benchmark turns present; %s", args.predictions, len(samples), len(expected), input_audit)
    inter = args.output_dir / "intermediate"
    paths = {k: inter / v for k, v in FILES.items()}

    if args.stage in ("all", "judge"):
        generate = build_judge(args)
        my_expected, my_samples = shard_rows(expected, args), shard_rows(samples, args)
        decompose(generate, my_expected, answer_field="ground_truth", cache_path=args.gt_cache,
                  write_path=shard_path(args.gt_cache, args.shard_index, args.num_shards),
                  prompt_template=decompose_prompt, max_passes=args.max_passes)
        decompose(generate, my_samples, answer_field="prediction", cache_path=paths["pred"],
                  write_path=shard_path(paths["pred"], args.shard_index, args.num_shards),
                  prompt_template=decompose_prompt, max_passes=args.max_passes)
        index = {s["sample_id"]: s for s in my_samples}
        gt_sel, _ = select_facts(read_with_shards(args.gt_cache), {t["sample_id"]: t for t in my_expected}, "ground_truth")
        pred_sel, _ = select_facts(read_with_shards(paths["pred"]), index, "prediction")
        zero_ids = {r["sample_id"] for r in pred_sel
                    if r.get("status") == "ok" and is_model_failure_zero(r, index[r["sample_id"]]["prediction"])}
        for direction, facts in (("recall", gt_sel), ("precision", pred_sel)):
            entail(generate, my_samples, facts, direction=direction, cache_path=paths[direction],
                   write_path=shard_path(paths[direction], args.shard_index, args.num_shards),
                   prompt_template=entail_prompt, max_passes=args.max_passes, zero_ids=zero_ids)
        if args.stage == "judge" or sharded:
            LOG.info("Judging finished%s. Run with --stage score to aggregate.", " for this shard" if sharded else "")
            return 0

    skipped = args.skipped if args.skipped is not None else [args.predictions.parent / "skipped.json"]
    terminal = load_terminal_failures(skipped)
    info = {str(r["id"]): {"video_id": r.get("video_id"), "video_duration": r.get("video_duration")} for r in dataset}
    per_turn, per_dialogue, summary = score(
        expected, samples, outputs,
        gt_records=read_with_shards(args.gt_cache),
        pred_records=read_with_shards(paths["pred"]),
        recall_records=read_with_shards(paths["recall"]),
        precision_records=read_with_shards(paths["precision"]),
        terminal_failures=terminal, dialogue_info=info,
    )
    summary = {
        "experiment": args.experiment,
        "dataset": args.dataset.name,
        "dataset_sha256": sha256_file(args.dataset),
        "predictions_sha256": sha256_file(args.predictions),
        **summary,
        "input_audit": input_audit,
        "judge": {
            "model": args.judge_model,
            "thinking": False,
            "decoding": "greedy" if args.temperature == 0 else f"temperature={args.temperature}",
            "max_new_tokens": args.max_new_tokens,
            "decompose_prompt": args.decompose_prompt.name,
            "decompose_text_sha256": text_sha256(decompose_prompt),
            "entail_prompt": args.entail_prompt.name,
            "entail_text_sha256": text_sha256(entail_prompt),
            "cache_identity_version": VERSION,
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_jsonl(args.output_dir / "per_turn_metrics.jsonl", per_turn)
    write_jsonl(args.output_dir / "per_dialogue_metrics.jsonl", per_dialogue)
    write_json(args.output_dir / "summary.json", summary)
    pct = lambda v: "n/a" if v is None else f"{100 * v:.2f}"  # noqa: E731
    rpd = summary["rpd_sec"]
    LOG.info("%s: R=%s P=%s F1=%s RPD=%s s over %d dialogues (%d pending)", args.experiment, pct(summary["recall"]),
             pct(summary["precision"]), pct(summary["f1"]), "n/a" if rpd is None else f"{rpd:.2f}",
             summary["num_dialogues"], summary["num_pending_dialogues"])
    if not summary["quality_complete"]:
        LOG.warning("Scores withheld: %s. Re-run --stage judge (it resumes) to fill the gaps.", summary["pending_reasons"])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
