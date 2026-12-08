"""Fact decomposition and bidirectional entailment with resumable caches.

Recall direction:    each reference (GT) fact is judged against the model answer.
Precision direction: each model-answer fact is judged against the reference answer.

All outputs are appended to JSONL files as they are produced; re-running
the same command resumes and only computes what is missing or failed.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Callable

from .cache import VERSION, select_facts, select_judgments
from .jsonio import append_jsonl, read_with_shards
from .textutil import parse_entailment_response, parse_fact_response

LOG = logging.getLogger("streammt_scoring")

LITERAL_FACT_RETRY_SUFFIX = (
    "\n\nExtraction retry: extract the literal factual statements in the Answer even when they are off-topic, "
    "quoted, or repeated. Do not assess whether they answer the Question. Deduplicate identical statements; "
    "do not invent information. Return an empty Claims list only if the Answer truly contains no factual statements."
)
DEVICE_ERROR_TOKENS = ("out of memory", "triton", "cuda error", "device-side assert")


def _metadata(sample: dict[str, Any]) -> dict[str, Any]:
    return {k: sample.get(k) for k in ("sample_id", "dataset_id", "video_id", "turn", "question", "ground_truth", "prediction")}


def _raise_on_device_error(error: str | None) -> None:
    if error and any(t in error.lower() for t in DEVICE_ERROR_TOKENS):
        raise RuntimeError("Judge device failed; aborting so the run can be resumed in a clean process: " + error)


def decompose(
    generate: Callable[[str], str],
    samples: list[dict[str, Any]],
    *,
    answer_field: str,
    cache_path: Path,
    write_path: Path,
    prompt_template: str,
    max_passes: int = 3,
) -> None:
    """Decompose `answer_field` ("ground_truth" or "prediction") of each sample into atomic facts.

    Reads `cache_path` (+ shard siblings), appends new records to `write_path`.
    Empty predictions are never sent to the judge: they score zero downstream.
    """
    index = {s["sample_id"]: s for s in samples}
    todo = [s for s in samples if answer_field != "prediction" or s["prediction"].strip()]
    for attempt in range(1, max_passes + 1):
        cached, _ = select_facts(read_with_shards(cache_path), index, answer_field)
        done = {r["sample_id"] for r in cached if r.get("status") == "ok"}
        pending = [s for s in todo if s["sample_id"] not in done]
        LOG.info("%s decomposition pass %d: %d done, %d pending", answer_field, attempt, len(done), len(pending))
        if not pending:
            return
        for i, sample in enumerate(pending, 1):
            prompt = prompt_template.format(question=sample["question"], answer=sample[answer_field])
            raw, initial_raw, facts, error, zero = "", None, [], None, False
            try:
                raw = generate(prompt)
                try:
                    facts = parse_fact_response(raw)
                except ValueError as parse_error:
                    # For model answers only: one extraction retry when the judge
                    # returned an empty claim list for a non-empty answer.
                    if answer_field != "prediction" or "No non-empty facts" not in str(parse_error):
                        raise
                    initial_raw = raw
                    raw = generate(prompt + LITERAL_FACT_RETRY_SUFFIX)
                    try:
                        facts = parse_fact_response(raw)
                    except ValueError as retry_error:
                        if "No non-empty facts" not in str(retry_error):
                            raise
                        # The answer contains no factual statement at all (e.g. only
                        # repeated headings): score it like an empty answer.
                        facts, zero = [], True
                status = "ok"
            except Exception as exc:  # noqa: BLE001 - every failure is recorded and retried
                facts, status, error = [], "failed", repr(exc)
                LOG.warning("%s decomposition failed for %s: %s", answer_field, sample["sample_id"], error)
            append_jsonl(write_path, [{
                **_metadata(sample),
                "answer_field": answer_field,
                "facts": facts,
                "status": status,
                "error": error,
                "raw_response": raw,
                "cache_identity_version": VERSION,
                "initial_decompose_raw_response": initial_raw,
                "decompose_retry_policy": "literal_fact_retry_v1" if initial_raw is not None else None,
                **({"model_failure_zero": True, "model_failure_prediction_sha256": text_sha256(sample["prediction"]),
                    "model_failure_reason": "no factual statement extracted after literal retry"} if zero else {}),
            }])
            _raise_on_device_error(error)
            if i % 100 == 0:
                LOG.info("%s decomposition: %d/%d", answer_field, i, len(pending))


def entail(
    generate: Callable[[str], str],
    samples: list[dict[str, Any]],
    fact_records: list[dict[str, Any]],
    *,
    direction: str,
    cache_path: Path,
    write_path: Path,
    prompt_template: str,
    max_passes: int = 3,
    zero_ids: set[str] = frozenset(),
) -> None:
    """Judge every fact of `fact_records` against the opposite answer.

    direction "recall":    GT facts vs. the (cleaned) model answer.
    direction "precision": prediction facts vs. the reference answer.
    """
    evidence_field = "prediction" if direction == "recall" else "ground_truth"
    index = {s["sample_id"]: s for s in samples}
    facts = [r for r in fact_records if r.get("status") == "ok" and r["sample_id"] in index]
    if direction == "recall":
        # Empty / fact-free model answers score zero; their GT facts are not judged.
        facts = [r for r in facts if index[r["sample_id"]]["prediction"].strip() and r["sample_id"] not in zero_ids]
    for attempt in range(1, max_passes + 1):
        cached, _ = select_judgments(read_with_shards(cache_path), facts, index, direction)
        done = {(r["sample_id"], int(r["fact_id"])) for r in cached if r.get("status") == "ok"}
        pending = [(r, f) for r in facts for f in r.get("facts", []) if (r["sample_id"], int(f["fact_id"])) not in done]
        LOG.info("%s entailment pass %d: %d done, %d pending", direction, attempt, len(done), len(pending))
        if not pending:
            return
        for i, (record, fact) in enumerate(pending, 1):
            sample = index[record["sample_id"]]
            raw, error = "", None
            try:
                prompt = prompt_template.format(
                    question=sample["question"], llm_answer=sample[evidence_field], answer=fact["fact"]
                )
                raw = generate(prompt)
                parsed = parse_entailment_response(raw)
                status = "ok"
            except Exception as exc:  # noqa: BLE001
                parsed, status, error = {"entails": None, "reason": ""}, "failed", repr(exc)
                LOG.warning("%s entailment failed for %s fact %s: %s", direction, sample["sample_id"], fact["fact_id"], error)
            append_jsonl(write_path, [{
                **_metadata(sample),
                "direction": direction,
                "evidence_field": evidence_field,
                "fact_id": int(fact["fact_id"]),
                "fact": fact["fact"],
                "entails": parsed["entails"],
                "reason": parsed["reason"],
                "status": status,
                "error": error,
                "raw_response": raw,
                "cache_identity_version": VERSION,
            }])
            _raise_on_device_error(error)
            if i % 500 == 0:
                LOG.info("%s entailment: %d/%d", direction, i, len(pending))


def text_sha256(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def is_model_failure_zero(record: dict[str, Any], prediction: str) -> bool:
    """Prediction decomposition flagged as containing no factual statement (scored as zero)."""
    return bool(record.get("model_failure_zero") and record.get("model_failure_prediction_sha256") == text_sha256(prediction))
