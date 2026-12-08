"""Answer cleaning and robust parsing of judge-model outputs.

The cleaned prediction text is part of the cache identity of every fact and
judgment, so these functions must stay deterministic: any change in their
output invalidates cached facts and judgments.
"""

from __future__ import annotations

import json
import re
from typing import Any


THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
REASONING_MARKERS = (
    "thinking process:",
    "1.  **analyze the request:**",
    "1. **analyze the request:**",
    "**analyze the request:**",
    "analyze the request:",
    "evaluate the provided information:",
    "the user wants",
)


def clean_model_answer(text: str | None) -> str:
    """Remove hidden reasoning blocks (e.g. <think>...</think>) from a model answer."""
    if not text:
        return ""
    cleaned = str(text).strip()
    had_unclosed_think = "<think>" in cleaned.lower() and "</think>" not in cleaned.lower()
    cleaned = THINK_RE.sub("", cleaned).strip()
    if "<think>" in cleaned.lower():
        after_think = re.sub(r"(?is)^.*?<think>", "", cleaned, count=1).strip()
        answer_match = re.search(r"(?is)(?:final answer|answer)\s*:\s*(.+)$", after_think)
        cleaned = answer_match.group(1).strip() if answer_match else after_think

    lowered = cleaned.lower()
    if had_unclosed_think and any(marker in lowered for marker in REASONING_MARKERS):
        answer_match = re.search(r"(?is)(?:final answer|answer)\s*:\s*(.+)$", cleaned)
        return answer_match.group(1).strip() if answer_match else ""

    if any(marker in lowered for marker in REASONING_MARKERS):
        lines = cleaned.splitlines()
        answer_start = None
        for idx, line in enumerate(lines):
            stripped = line.strip()
            low = stripped.lower()
            if not stripped:
                continue
            if low.startswith(("final answer:", "answer:")):
                answer_start = idx
                break
            if idx > 0 and not re.match(
                r"^(\d+[\).]|[-*]|\*\*|input:|task:|constraint:|audio transcript:|visual memory:)",
                stripped,
                re.IGNORECASE,
            ):
                if not any(marker in low for marker in REASONING_MARKERS):
                    answer_start = idx
                    break
        if answer_start is not None:
            cleaned = "\n".join(lines[answer_start:]).strip()

    cleaned = re.sub(r"(?im)^\s*(final answer|answer)\s*:\s*", "", cleaned).strip()
    return cleaned.replace("<think>", "").replace("</think>", "").strip()


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from plain text or a fenced markdown block."""
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.IGNORECASE | re.DOTALL)
    if fenced:
        stripped = fenced.group(1).strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start < 0 or end <= start:
            raise
        parsed = json.loads(stripped[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


def parse_fact_response(text: str) -> list[dict[str, Any]]:
    """Parse a decomposition output into [{"fact_id": int, "fact": str}, ...].

    Accepts either a JSON object with a "facts" list or the bracketed
    "Claims: [ ... ]" list requested by the decomposition prompt.
    """
    try:
        parsed = extract_json_object(text)
        facts = parsed.get("facts")
        # A plain Claims list may contain code such as `${}`. The JSON
        # extractor can successfully parse that incidental `{}`; it is not the
        # response schema. Fall back to the list, not a false schema failure.
        if not isinstance(facts, list):
            facts = _extract_claim_list(text) if "[" in text and "]" in text else None
    except Exception:
        facts = _extract_claim_list(text)
    if not isinstance(facts, list):
        raise ValueError("Missing list field: facts")
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(facts, start=1):
        if isinstance(item, str):
            fact = item.strip()
            fact_id = idx
        elif isinstance(item, dict):
            fact = str(item.get("fact", "")).strip()
            fact_id = item.get("fact_id", idx)
        else:
            continue
        if not fact:
            continue
        if fact in {"...", "…"}:
            continue
        try:
            fact_id = int(fact_id)
        except (TypeError, ValueError):
            fact_id = idx
        normalized.append({"fact_id": fact_id, "fact": fact})
    if not normalized:
        raise ValueError("No non-empty facts returned")
    return normalized


def _extract_claim_list(text: str) -> list[str]:
    stripped = text.strip()
    if "Claims:" in stripped:
        stripped = stripped.split("Claims:", 1)[1].strip()
    start = stripped.find("[")
    end = stripped.rfind("]")
    if start >= 0 and end > start:
        stripped = stripped[start + 1 : end]
    lines = []
    for line in stripped.splitlines():
        item = line.strip()
        if not item or item in {"[", "]"}:
            continue
        if item.startswith("- "):
            item = item[2:].strip()
        item = item.rstrip(",").strip()
        if item:
            lines.append(item)
    return lines


def parse_entailment_response(text: str) -> dict[str, Any]:
    """Parse an entailment judgment into {"entails": bool, "reason": str}."""
    normalized_text = text.lower().replace("*", "")
    matches = re.findall(r"answer\s+(?:is|as)\s+(true|false)|answer\s*:\s*(true|false)", normalized_text)
    flat_matches = [value for match in matches for value in match if value]
    if flat_matches:
        return {"entails": flat_matches[-1] == "true", "reason": text.strip()}

    json_bool_match = re.search(r'"entails"\s*:\s*(true|false)', normalized_text)
    if json_bool_match:
        return {"entails": json_bool_match.group(1) == "true", "reason": text.strip()}

    # The judge occasionally emits malformed-but-unambiguous JSON such as
    # {"ent: true, ...} or {entails: true, ...} before drifting into junk.
    # Use the first explicit entailment boolean as the judgment.
    loose_bool_match = re.search(r"[\"']?\bent(?:ails)?[\"']?\s*[:=]\s*(true|false)", normalized_text)
    if loose_bool_match:
        return {"entails": loose_bool_match.group(1) == "true", "reason": text.strip()}

    parsed = extract_json_object(text)
    entails = parsed.get("entails")
    if isinstance(entails, str):
        lowered = entails.strip().lower()
        if lowered in {"true", "yes", "1"}:
            entails = True
        elif lowered in {"false", "no", "0"}:
            entails = False
    if not isinstance(entails, bool):
        raise ValueError("Missing boolean field: entails")
    return {"entails": entails, "reason": str(parsed.get("reason", "")).strip()}
