"""Turn-level samples built from the benchmark file and a predictions file.

The benchmark file is authoritative for questions and reference answers.
Predictions are matched by dialogue id (``dataset_id`` or ``id``) and turn
number. The prediction text is cleaned with ``clean_model_answer`` before
it is decomposed or judged.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .jsonio import read_json, read_jsonl
from .textutil import clean_model_answer


def sample_id(dialogue_id: str, turn: int) -> str:
    return f"{dialogue_id}::turn_{turn}"


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"Benchmark file must be a JSON list of dialogues: {path}")
    ids = [str(r["id"]) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate dialogue ids in {path}")
    return rows


def dataset_turns(dataset: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per benchmark turn with question and reference answer."""
    result = []
    for row in dataset:
        did = str(row["id"])
        for index, turn in enumerate(row.get("dialogue") or [], 1):
            number = int(turn.get("turn") or index)
            result.append({
                "sample_id": sample_id(did, number),
                "dataset_id": did,
                "video_id": row.get("video_id"),
                "turn": number,
                "question": str(turn.get("q") or ""),
                "ground_truth": str(turn.get("a") or ""),
            })
    ids = [t["sample_id"] for t in result]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate (dialogue id, turn) pairs in benchmark file")
    return result


def load_predictions(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if p.suffix == ".jsonl":
        return read_jsonl(p)
    data = read_json(p)
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    raise ValueError(f"Unsupported prediction file shape: {p}")


def prediction_turns(predictions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Map sample_id -> raw prediction turn record (including timing fields)."""
    result: dict[str, dict[str, Any]] = {}
    for row in predictions:
        did = str(row.get("dataset_id") or row.get("id") or "")
        if not did:
            continue
        for idx, turn in enumerate(row.get("turns") or row.get("dialogue") or [], start=1):
            if not isinstance(turn, dict):
                continue
            sid = sample_id(did, int(turn.get("turn") or idx))
            if sid in result:
                raise ValueError(f"Duplicate prediction for {sid}")
            result[sid] = dict(turn, dataset_id=did)
    return result


def raw_prediction_text(turn: dict[str, Any]) -> str:
    return str(turn.get("prediction") or turn.get("predict") or turn.get("response") or "")


def build_samples(dataset, predictions, *, strict: bool = True):
    """Return (samples, outputs, audit).

    samples: one dict per benchmark turn that has a prediction record, with the
             fields used as cache identity (question, ground_truth, prediction).
    outputs: sample_id -> raw prediction turn record (for timing fields).
    """
    expected = dataset_turns(dataset)
    wanted = {t["sample_id"] for t in expected}
    outputs = prediction_turns(predictions)
    audit = Counter()
    extra = set(outputs) - wanted
    if extra:
        audit["prediction_turns_outside_dataset"] = len(extra)
        audit["prediction_dialogues_outside_dataset"] = len({outputs[s]["dataset_id"] for s in extra})
    samples = []
    for meta in expected:
        turn = outputs.get(meta["sample_id"])
        if turn is None:
            continue
        for field, key in (("question", "question"), ("ground_truth", "reference_answer")):
            given = turn.get(key)
            if given is not None and str(given) != meta[field]:
                audit[f"{field}_mismatch"] += 1
                if strict:
                    raise ValueError(
                        f"{meta['sample_id']}: prediction file {key!r} differs from the benchmark file; "
                        "check that predictions were produced on this benchmark split "
                        "(use --allow-text-mismatch to score against the benchmark text anyway)."
                    )
        samples.append(dict(meta, prediction=clean_model_answer(raw_prediction_text(turn))))
    outputs = {k: v for k, v in outputs.items() if k in wanted}
    return expected, samples, outputs, dict(audit)


TERMINAL_REASON_TOKENS = ("empty-answer retry also returned empty", "empty answer after retry",
                          "empty_answer", "no final answer after retry")
TECHNICAL_REASON_TOKENS = ("out of memory", "outofmemory", "oom", "killed", "filenotfound", "no such file",
                           "keyboardinterrupt", "cuda error", "decode failed")


def is_terminal_model_failure(record: dict[str, Any]) -> bool:
    """A dialogue skipped by the runner because the model kept returning an empty answer.

    Only explicit model-output failures count; technical failures (OOM,
    missing files, interrupts) never do -- those dialogues must be re-run.
    """
    reason = str(record.get("reason") or record.get("error") or "").lower()
    return any(t in reason for t in TERMINAL_REASON_TOKENS) and not any(t in reason for t in TECHNICAL_REASON_TOKENS)


def load_terminal_failures(paths) -> set[str]:
    failures: set[str] = set()
    for path in paths:
        p = Path(path)
        if not p.exists():
            continue
        data = read_json(p)
        for record in data if isinstance(data, list) else []:
            if isinstance(record, dict) and is_terminal_model_failure(record):
                failures.add(str(record.get("dataset_id") or record.get("id")))
    return failures
