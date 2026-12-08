"""Benchmark aggregation of atomic-fact judgments.

Per turn t of a dialogue:
    G_t = #reference facts,       E^R_t = #reference facts entailed by the model answer
    M_t = #model-answer facts,    E^P_t = #model-answer facts entailed by the reference answer
Per dialogue (facts pooled over its turns):
    R = sum E^R / sum G,  P = sum E^P / sum M  (0 when the denominator is 0),
    F1 = 2PR / (P + R)    (0 when P + R = 0)
Benchmark score: unweighted mean of R, P and F1 over dialogues.

Failed / empty answers (an empty answer after reasoning removal, an answer from
which the judge extracts no factual statement even after the literal-extraction
retry, or a dialogue the runner skipped because the model kept returning empty
answers) count as
zero entailed facts and zero model facts; their reference facts still count.
Technical gaps (missing predictions, failed decompositions or judgments) are
never zero-filled: the affected dialogue is "pending" and the score is
withheld until the gap is filled.

RPD = mean over all observed turns of the per-turn request processing delay computed by
``timing.dialogue_rpd`` (one sequential virtual clock per dialogue, identical for every method);
turns without a recorded first-answer-token time are not imputed.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from .cache import select_facts, select_judgments
from .pipeline import is_model_failure_zero
from .timing import RPD_FIELD, dialogue_rpd

AGGREGATION = "pool_facts_within_dialogue_then_macro"
TIMING_FIELDS = (RPD_FIELD,)


def harmonic(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _judgment_counts(records):
    entailed, judged, failed = Counter(), Counter(), Counter()
    for r in records:
        sid = str(r.get("sample_id") or "")
        if r.get("status") == "ok":
            judged[sid] += 1
            if r.get("entails") is True:
                entailed[sid] += 1
        else:
            failed[sid] += 1
    return entailed, judged, failed


def score(
    expected: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    outputs: dict[str, dict[str, Any]],
    *,
    gt_records: list[dict[str, Any]],
    pred_records: list[dict[str, Any]],
    recall_records: list[dict[str, Any]],
    precision_records: list[dict[str, Any]],
    terminal_failures: set[str] = frozenset(),
    dialogue_info: dict[str, dict[str, Any]] | None = None,
):
    """Return (per_turn, per_dialogue, summary) following the policy above."""
    index = {s["sample_id"]: s for s in samples}
    gt_index = {t["sample_id"]: t for t in expected}  # GT identity does not need a prediction
    gt_sel, gt_audit = select_facts(gt_records, gt_index, "ground_truth")
    pred_sel, pred_audit = select_facts(pred_records, index, "prediction")
    rec_sel, rec_audit = select_judgments(recall_records, gt_sel, index, "recall")
    pre_sel, pre_audit = select_judgments(precision_records, pred_sel, index, "precision")
    gt = {r["sample_id"]: r for r in gt_sel}
    pred = {r["sample_id"]: r for r in pred_sel}
    r_ent, r_judged, r_failed = _judgment_counts(rec_sel)
    p_ent, p_judged, p_failed = _judgment_counts(pre_sel)

    audit = Counter()
    per_turn: list[dict[str, Any]] = []
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    timing: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_dialogue: dict[str, list[tuple[int, str, dict[str, Any]]]] = defaultdict(list)
    for sid, rec in outputs.items():
        by_dialogue[str(rec.get("dataset_id"))].append((int(sid.rsplit("_", 1)[-1]) if sid.rsplit("_", 1)[-1].isdigit() else 0, sid, rec))
    rpd_by_sid: dict[str, float | None] = {}
    for did_turns in by_dialogue.values():
        did_turns.sort(key=lambda x: x[0])
        for (_, sid, _), value in zip(did_turns, dialogue_rpd([rec for _, _, rec in did_turns])):
            rpd_by_sid[sid] = value
    for meta in expected:
        sid, did = meta["sample_id"], meta["dataset_id"]
        sample = index.get(sid)
        terminal = sample is None and did in terminal_failures
        pr = pred.get(sid)
        empty = sample is not None and (not sample["prediction"].strip()
                                        or bool(pr and pr.get("status") == "ok" and is_model_failure_zero(pr, sample["prediction"])))
        g = gt.get(sid)
        ng = len(g.get("facts") or []) if g and g.get("status") == "ok" else 0
        issue = None
        counts = None
        if sample is None and not terminal:
            issue = "missing_prediction"
            audit["missing_prediction_turns"] += 1
        elif not g or g.get("status") != "ok":
            issue = "gt_decomposition_missing_or_failed"
        elif empty or terminal:
            counts = (0, 0, 0)
            audit["model_failure_turns"] += 1
            if terminal:
                audit["terminal_missing_turns"] += 1
        else:
            if not pr or pr.get("status") != "ok":
                issue = "prediction_decomposition_missing_or_failed"
            elif r_failed[sid] or p_failed[sid]:
                issue = "entailment_judgment_failed"
            elif r_judged[sid] != ng or p_judged[sid] != len(pr.get("facts") or []):
                issue = "entailment_judgments_incomplete"
            else:
                counts = (len(pr["facts"]), r_ent[sid], p_ent[sid])
        entry = dict(meta)
        entry.pop("question", None)
        entry.pop("ground_truth", None)
        if issue:
            audit["pending_turns"] += 1
            entry.update(status="pending", pending_reason=issue, recall=None, precision=None, f1=None)
        else:
            npf, nre, npe = counts
            rec = nre / ng if ng else 0.0
            pre = npe / npf if npf else 0.0
            entry.update(status="model_failure" if (empty or terminal) else "ok", num_gt_facts=ng,
                         num_pred_facts=npf, num_recall_entailed=nre, num_precision_entailed=npe,
                         recall=rec, precision=pre, f1=harmonic(pre, rec))
        for field in TIMING_FIELDS:
            value = rpd_by_sid.get(sid)
            entry[field] = float(value) if finite_number(value) else None
            if entry[field] is not None:
                timing[did][field].append(entry[field])
        per_turn.append(entry)
        groups[did].append(entry)

    per_dialogue = []
    for did, turns in groups.items():
        row: dict[str, Any] = {"dataset_id": did, **(dialogue_info or {}).get(did, {}), "num_turns": len(turns)}
        for field in TIMING_FIELDS:
            values = timing[did][field]
            row[f"{field}_sum"] = sum(values)
            row[f"{field}_count"] = len(values)
        if any(t["status"] == "pending" for t in turns):
            row.update(status="pending", recall=None, precision=None, f1=None)
        else:
            ng = sum(t["num_gt_facts"] for t in turns)
            npf = sum(t["num_pred_facts"] for t in turns)
            nre = sum(t["num_recall_entailed"] for t in turns)
            npe = sum(t["num_precision_entailed"] for t in turns)
            rec = nre / ng if ng else 0.0
            pre = npe / npf if npf else 0.0
            row.update(status="ok", num_gt_facts=ng, num_pred_facts=npf, num_recall_entailed=nre,
                       num_precision_entailed=npe, num_model_failure_turns=sum(t["status"] == "model_failure" for t in turns),
                       recall=rec, precision=pre, f1=harmonic(pre, rec))
        per_dialogue.append(row)

    summary = summarize(per_dialogue)
    summary.update(
        num_expected_turns=len(expected),
        num_predicted_turns=len(samples),
        audit=dict(audit),
        pending_reasons=dict(Counter(t["pending_reason"] for t in per_turn if t["status"] == "pending")),
        pending_examples=[t["sample_id"] for t in per_turn if t["status"] == "pending"][:20],
        terminal_model_failure_ids=sorted(terminal_failures & set(groups)),
        cache_selection_audit=dict(gt=gt_audit, pred=pred_audit, recall=rec_audit, precision=pre_audit),
    )
    return per_turn, per_dialogue, summary


def summarize(per_dialogue: list[dict[str, Any]]) -> dict[str, Any]:
    """Benchmark-level numbers from per-dialogue rows (also used after cohort filtering)."""
    n = len(per_dialogue)
    complete = n > 0 and all(r["status"] == "ok" for r in per_dialogue)
    out: dict[str, Any] = {
        "aggregation": AGGREGATION,
        "num_dialogues": n,
        "num_turns": sum(r["num_turns"] for r in per_dialogue),
        "num_pending_dialogues": sum(r["status"] != "ok" for r in per_dialogue),
        "quality_complete": complete,
    }
    for metric in ("recall", "precision", "f1"):
        out[metric] = sum(r[metric] for r in per_dialogue) / n if complete else None
    for field in TIMING_FIELDS:
        total = sum(r[f"{field}_sum"] for r in per_dialogue)
        count = sum(r[f"{field}_count"] for r in per_dialogue)
        out[f"{field}_mean"] = total / count if count else None
        out[f"{field}_observed_turns"] = count
    out["rpd_sec"] = out[f"{RPD_FIELD}_mean"]
    out["rpd_observed_turns"] = out[f"{RPD_FIELD}_observed_turns"]
    return out
