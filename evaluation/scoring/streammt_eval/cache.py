"""Content-aware selection of cached facts and judgments.

Every cached record stores the exact text it was computed from (question,
reference answer, cleaned prediction, fact text). A cached record is reused
only when that text still matches the current sample; IDs alone never
identify a judge request. This makes it safe to share one ground-truth fact
cache across all experiments of a split and to resume interrupted runs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

# Cache identity tag written into every newly computed record. For a sample with
# several valid cached records, those carrying this tag are preferred.
VERSION = "content_identity_v1"


def recover_fact(row: dict[str, Any], answer_field: str) -> dict[str, Any]:
    """Re-parse a prediction decomposition that failed only on output schema."""
    if answer_field != "prediction":
        return row
    if row.get("status") != "ok" and "Missing list field" in str(row.get("error")):
        try:
            from .textutil import parse_fact_response

            facts = parse_fact_response(str(row.get("raw_response") or ""))
            return dict(row, status="ok", facts=facts, recovered_from_raw=True,
                        original_decompose_error=row.get("error"), error=None)
        except (ValueError, TypeError):
            pass
    return row


def matches(row: dict[str, Any], sample: dict[str, Any], fields: tuple[str, ...]) -> bool:
    return all(str(row.get(k) or "") == str(sample.get(k) or "") for k in fields)


def fact_signature(row: dict[str, Any]):
    facts = row.get("facts")
    if row.get("status") != "ok" or not isinstance(facts, list):
        return None
    result = []
    seen = set()
    for f in facts:
        fid = f.get("fact_id")
        if isinstance(fid, bool) or not isinstance(fid, int) or fid < 1 or fid in seen or not str(f.get("fact") or "").strip():
            return None
        seen.add(fid)
        result.append((fid, str(f["fact"])))
    return tuple(result)


def select_facts(records, samples=None, answer_field="prediction"):
    """Pick one decomposition per sample_id.

    Returns (selected_records, audit). A sample whose only records are
    failures/invalid gets a single record with status "failed".
    If several valid records disagree (e.g. two concurrent writers), the most
    recently written one is used and the conflict is counted in the audit.
    """
    groups = defaultdict(list)
    audit = Counter()
    for row in records:
        row = recover_fact(row, answer_field)
        sid = str(row.get("sample_id") or "")
        if not sid:
            audit["invalid_fact_record"] += 1
            continue
        if samples is not None:
            sample = samples.get(sid)
            if sample is None:
                audit["out_of_scope_fact_records"] += 1
                continue
            if not matches(row, sample, ("question", answer_field)):
                audit["stale_fact_record"] += 1
                continue
        groups[sid].append(row)
    selected = []
    for sid, rows in groups.items():
        valid = [r for r in rows if fact_signature(r) is not None]
        current = [r for r in valid if r.get("cache_identity_version") == VERSION]
        if current:
            valid = current
        signatures = {fact_signature(r) for r in valid}
        if valid:
            if len(signatures) > 1:
                audit["conflicting_fact_sets_latest_used"] += 1
            else:
                audit["duplicate_fact_records"] += len(valid) - 1
            selected.append(valid[-1])
        else:
            selected.append(dict(rows[-1], status="failed", facts=[]))
    return selected, dict(audit)


def select_judgments(records, fact_records, samples=None, direction="recall"):
    """Pick one judgment per (sample_id, fact_id) that matches the current fact text and evidence."""
    facts = {str(r["sample_id"]): dict(fact_signature(r) or ()) for r in fact_records if r.get("status") == "ok"}
    groups = defaultdict(list)
    audit = Counter()
    for row in records:
        sid = str(row.get("sample_id") or "")
        fid = row.get("fact_id")
        if samples is not None and sid not in samples:
            audit["out_of_scope_judgments"] += 1
            continue
        if sid not in facts or fid not in facts[sid] or ("fact" in row and str(row["fact"]) != facts[sid][fid]):
            audit["stale_or_unknown_fact_judgments"] += 1
            continue
        if row.get("direction", direction) != direction:
            audit["wrong_direction_judgments"] += 1
            continue
        if samples is not None:
            sample = samples.get(sid)
            if sample is None or not matches(row, sample, ("question", "ground_truth", "prediction")):
                audit["stale_evidence_judgments"] += 1
                continue
        groups[(sid, fid)].append(row)
    selected = []
    for _key, rows in groups.items():
        valid = [r for r in rows if r.get("status") == "ok" and isinstance(r.get("entails"), bool)]
        current = [r for r in valid if r.get("cache_identity_version") == VERSION]
        if current:
            valid = current
        labels = {r["entails"] for r in valid}
        if valid:
            if len(labels) > 1:
                audit["conflicting_judgments_latest_used"] += 1
            else:
                audit["duplicate_judgments"] += len(valid) - 1
            selected.append(valid[-1])
        else:
            selected.append(dict(rows[-1], status="failed", entails=None))
    return selected, dict(audit)
