"""Request processing delay (RPD) with one accounting rule for every method.

RPD of a turn is the time from the arrival of the question to the first token of the final answer
(thinking tokens, if any, are not counted as answer tokens). It is computed here from the raw stage
timings that every runner records, with a single sequential virtual clock per dialogue:

* One worker executes everything sequentially (stream / memory updates, context management, answer
  generation, post-answer updates).
* Background work for the stream segment that ends at the question time (frame processing and memory
  updates: ``pre_question_compute_sec``) may start when the segment starts
  (``timestamp - stream_interval_sec``) or when the worker becomes free, whichever is later. Work that has
  not finished when the question arrives delays the answer.
* A question arrives at its timestamp, but never before the previous answer has been fully generated.
* After arrival, the worker runs the question-time work (``asr_load_sec`` + ``context_management_sec`` +
  ``inference_before_answer_sec`` + ``question_time_video_processing_sec``) and then generates the answer (``answer_first_token_sec`` to the first
  answer token, ``answer_full_generate_sec`` in total). ``post_answer_memory_update_sec`` keeps the worker
  busy after the answer.

So, per turn k:

    arrival_k  = max(timestamp_k, answer_done_{k-1})
    ready_k    = max(timestamp_k - stream_interval_k, busy_until) + background_k
    RPD_k      = max(0, ready_k - arrival_k) + question_time_work_k + first_answer_token_k

Methods that sample their evidence only after the question (Uniform, offline Uniform, Response-G1)
have no background work. Their evidence preparation is question-time work: Uniform-style runners
include it in ``inference_before_answer_sec``; runners that time it separately record it as
``question_time_video_processing_sec``.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

RPD_FIELD = "rpd_sec"


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value >= 0 else None


def _question_time(turn: dict[str, Any]) -> float | None:
    for key in ("timestamp", "segment_end", "question_timestamp"):
        value = _num(turn.get(key))
        if value is not None:
            return value
    return None


def evidence_prepared_after_question(turn: dict[str, Any]) -> bool:
    """True for methods whose evidence is sampled at question time (Uniform, Response-G1)."""
    flag = turn.get("evidence_prepared_after_question")
    if isinstance(flag, bool):
        return flag
    return "sample_start" in turn or "scene_graph_generation_sec" in turn


def question_time_video_processing(turn: dict[str, Any]) -> float:
    """Question-time frame preparation that is not already part of inference_before_answer_sec."""
    value = _num(turn.get("question_time_video_processing_sec"))
    if value is None and "scene_graph_generation_sec" in turn:  # Response-G1 records
        value = _num(turn.get("video_processing_sec"))
    return value or 0.0


def dialogue_rpd(turns: Iterable[dict[str, Any]]) -> list[float | None]:
    """RPD (seconds) for each turn of one dialogue, given its turn records in dialogue order.

    Returns None for a turn whose first-answer-token time was not recorded; the clock still advances.
    """
    busy_until = 0.0
    answer_done = 0.0
    out: list[float | None] = []
    for turn in turns:
        tau = _question_time(turn)
        if tau is None:
            out.append(None)
            continue
        interval = _num(turn.get("stream_interval_sec")) or 0.0
        if evidence_prepared_after_question(turn):
            background = 0.0
        else:
            background = _num(turn.get("pre_question_compute_sec"))
            if background is None:
                background = (_num(turn.get("video_processing_sec")) or 0.0) + (_num(turn.get("memory_update_sec")) or 0.0)
        question_work = sum(_num(turn.get(k)) or 0.0 for k in ("asr_load_sec", "context_management_sec", "inference_before_answer_sec"))
        question_work += question_time_video_processing(turn)
        first = _num(turn.get("answer_first_token_sec"))
        full = _num(turn.get("answer_full_generate_sec"))
        if full is None:
            full = first or 0.0
        post = _num(turn.get("post_answer_memory_update_sec")) or 0.0

        arrival = max(tau, answer_done)
        ready = max(max(0.0, tau - interval), busy_until) + background
        start = max(arrival, ready)
        out.append(None if first is None else (start - arrival) + question_work + first)
        answer_done = start + question_work + full
        busy_until = answer_done + post
    return out
