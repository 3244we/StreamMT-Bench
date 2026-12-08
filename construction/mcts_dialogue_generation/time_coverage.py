"""Time-coverage score.

Scores how evenly and widely the ask times of a multi-turn dialogue are spread
over the video duration. It is independent of the 6-dimension judge_evaluator
reward and serves as an auxiliary ranking signal, so that the saved dialogues
do not all cluster in the same part of the video.

Components (three dimensions combined):
1. ``span_ratio``    = (max(ts) - min(ts)) / video_duration
                       covered span, higher is better; measures whether the dialogue spans the video.
2. ``bin_coverage``  = N_filled / N_bins
                       split the video into N_bins equal segments and count how many contain ask_times;
                       directly penalizes "all packed into one time window".
3. ``uniformity``    = 1 - normalized_std(gaps)
                       based on the normalized std of gaps between consecutive ask_times; more uniform is higher.

Final ``score = 0.4 * span_ratio + 0.4 * bin_coverage + 0.2 * uniformity``
All terms are normalized to [0, 1] so they can be mixed with reward_normalized.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

DEFAULT_BIN_COUNT = 10
DEFAULT_ALPHA = 0.7  # reward weight
DEFAULT_BETA = 0.3   # time_coverage weight


def _coerce_floats(timestamps: Iterable) -> List[float]:
    out: List[float] = []
    for v in timestamps or []:
        if v is None:
            continue
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            continue
    return out


def compute_time_coverage(
    timestamps: Iterable,
    video_duration: Optional[float],
    n_bins: int = DEFAULT_BIN_COUNT,
) -> Dict[str, float]:
    """Compute the time-coverage score from a dialogue's ask_times.

    Args:
        timestamps: ask_time (seconds) of each turn. None/non-numeric values are ignored.
        video_duration: Total video duration (seconds). If <=0 or None, span/bin coverage become 0;
            uniformity can still be computed.
        n_bins: Number of bins; larger values penalize local clustering at a finer granularity.

    Returns:
        ``{score, span_ratio, bin_coverage, uniformity, n_turns,
           n_unique_timestamps, video_duration}``
        All ratio fields are clipped to [0, 1].
    """
    ts = sorted(_coerce_floats(timestamps))
    n = len(ts)
    n_unique = len(set(ts))

    duration = float(video_duration) if video_duration is not None else 0.0
    if duration <= 0:
        # No valid duration -> span_ratio / bin_coverage are meaningless, set to 0;
        # uniformity can still be computed from relative positions
        span_ratio = 0.0
        bin_coverage = 0.0
    elif n == 0:
        return {
            "score": 0.0,
            "span_ratio": 0.0,
            "bin_coverage": 0.0,
            "uniformity": 0.0,
            "n_turns": 0,
            "n_unique_timestamps": 0,
            "video_duration": duration,
        }
    else:
        span_ratio = max(0.0, min(1.0, (ts[-1] - ts[0]) / duration))
        # bin_coverage: split [0, duration] into n_bins and count bins hit by ask_times
        bins_filled = set()
        for t in ts:
            # Clip to bounds
            tt = min(max(t, 0.0), duration)
            idx = int(tt / duration * n_bins)
            if idx == n_bins:  # Last point exactly equals duration
                idx = n_bins - 1
            bins_filled.add(idx)
        bin_coverage = len(bins_filled) / float(n_bins)

    # uniformity: based on the normalized std of consecutive gaps
    if n >= 3:
        gaps = [ts[i + 1] - ts[i] for i in range(n - 1)]
        mean_gap = sum(gaps) / len(gaps)
        if mean_gap > 0:
            var = sum((g - mean_gap) ** 2 for g in gaps) / len(gaps)
            std = var ** 0.5
            # Normalizer = std / mean_gap (coefficient of variation); CV>=1 is treated as fully non-uniform
            cv = std / mean_gap
            uniformity = max(0.0, 1.0 - min(1.0, cv))
        else:
            # All timestamps identical -> no spread at all
            uniformity = 0.0
    elif n == 2:
        # Two points: uniform if they differ, 0 if identical
        uniformity = 1.0 if ts[0] != ts[1] else 0.0
    else:
        uniformity = 0.0

    score = 0.4 * span_ratio + 0.4 * bin_coverage + 0.2 * uniformity
    score = max(0.0, min(1.0, score))

    return {
        "score": score,
        "span_ratio": span_ratio,
        "bin_coverage": bin_coverage,
        "uniformity": uniformity,
        "n_turns": n,
        "n_unique_timestamps": n_unique,
        "video_duration": duration,
    }


def compute_combined_score(
    reward_normalized: Optional[float],
    coverage_score: Optional[float],
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
) -> float:
    """Ranking score combining reward and time coverage.

    - A missing term (None / NaN) is treated as 0 so it does not corrupt the sort key.
    - alpha+beta=1 is not enforced; these are only default weights.
    """
    def _safe(x: Optional[float]) -> float:
        import math as _math

        try:
            v = float(x)
        except (TypeError, ValueError):
            return 0.0
        if not _math.isfinite(v):  # NaN / ±inf
            return 0.0
        return v

    return alpha * _safe(reward_normalized) + beta * _safe(coverage_score)


def coverage_from_dialogue(
    dialogue: List[Dict],
    video_duration: Optional[float],
    n_bins: int = DEFAULT_BIN_COUNT,
) -> Dict[str, float]:
    """Convenience helper: compute coverage directly from a normalized dialogue (each turn has ``timestamp``)."""
    timestamps = [
        turn.get("timestamp")
        for turn in (dialogue or [])
        if isinstance(turn, dict)
    ]
    return compute_time_coverage(timestamps, video_duration, n_bins=n_bins)
