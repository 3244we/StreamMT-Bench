#!/usr/bin/env python3
"""Collect the selected MCTS dialogues of every video into one dataset file.

For each video, MCTS (``mcts_dialogue_generation/run_mcts_main.py``) writes
``<mcts_logs>/<video_id>/**/final_results.json``. Its ``best_dialogues`` list already holds the
dialogues selected by the construction rule: among the candidate dialogues that pass all validity
checks, those tied for the highest reward J = 0.7 * J_qual + 0.3 * J_time (the reward used during the
search, computed on the question timestamps recorded at runtime).

This script gathers them (the most recent run per video) and writes, under ``--output-dir``:

    <prefix>.json          list of dialogues (benchmark schema)
    <prefix>.jsonl         the same, one dialogue per line
    <prefix>_summary.json  counts

Each dialogue: {"id", "video_id", "video_duration", "num_turns",
                "dialogue": [{"turn", "q", "a", "timestamp", "used_facts"}], "reward", "judge_reward"}.

Programmatic use (as in run_construction.py / run_pipeline_single.py):
    run_collection(input_dir, output_dir, output_prefix)
    merge_video_into_dataset(input_dir, output_dir, video_id)   # concurrency-safe upsert of one video
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

DEFAULT_PREFIX = "final_multi_turn_dialogues"


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:  # unreadable or partially written file
        print(f"[WARN] Cannot read {path}: {exc}")
        return None


def _float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def find_runs(input_dir: Path, video_ids: Optional[Iterable[str]] = None) -> List[Tuple[Path, Dict[str, Any]]]:
    """All readable final_results.json files under input_dir (optionally restricted to video_ids)."""
    wanted = {str(v) for v in video_ids} if video_ids is not None else None
    runs = []
    for path in sorted(Path(input_dir).glob("**/final_results.json")):
        payload = _read_json(path)
        if not payload or not payload.get("video_id"):
            continue
        if wanted is not None and str(payload["video_id"]) not in wanted:
            continue
        runs.append((path, payload))
    return runs


def latest_run_per_video(runs: List[Tuple[Path, Dict[str, Any]]]) -> List[Tuple[Path, Dict[str, Any]]]:
    best: Dict[str, Tuple[Tuple[str, float], Path, Dict[str, Any]]] = {}
    for path, payload in runs:
        key = (str(payload.get("timestamp") or ""), path.stat().st_mtime)
        vid = str(payload["video_id"])
        if vid not in best or key > best[vid][0]:
            best[vid] = (key, path, payload)
    return [(p, d) for _, p, d in sorted(best.values(), key=lambda x: str(x[2]["video_id"]))]


def _turns(raw_dialogue: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    turns = []
    for idx, turn in enumerate(raw_dialogue or [], start=1):
        if not isinstance(turn, dict):
            continue
        q, a = str(turn.get("q") or "").strip(), str(turn.get("a") or "").strip()
        ts = _float(turn.get("timestamp"))
        if not q or not a or ts is None:
            return []  # incomplete dialogue record; skip the whole dialogue
        turns.append({"turn": int(turn.get("turn") or idx), "q": q, "a": a, "timestamp": ts,
                      "used_facts": list(turn.get("used_facts") or [])})
    return turns


def rows_from_runs(runs: List[Tuple[Path, Dict[str, Any]]], all_runs: bool = False) -> List[Dict[str, Any]]:
    selected = runs if all_runs else latest_run_per_video(runs)
    rows = []
    for path, payload in selected:
        vid = str(payload["video_id"])
        run_tag = str(payload.get("session_id") or path.parent.name)
        for item in sorted(payload.get("best_dialogues") or [], key=lambda x: x.get("iteration", -1)):
            turns = _turns(item.get("dialogue"))
            if not turns:
                continue
            rid = f"{vid}__{run_tag}__iter_{item.get('iteration')}" if all_runs else f"{vid}__iter_{item.get('iteration')}"
            rows.append({
                "id": rid,
                "video_id": vid,
                "video_duration": _float(payload.get("video_duration")),
                "num_turns": len(turns),
                "dialogue": turns,
                "reward": _float(item.get("combined_score", item.get("reward"))),
                "judge_reward": _float(item.get("judge_reward")),
            })
    return rows


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_outputs(rows: List[Dict[str, Any]], output_dir: Path, output_prefix: str = DEFAULT_PREFIX) -> Path:
    rows = sorted(rows, key=lambda r: (r["video_id"], r["id"]))
    output_dir = Path(output_dir)
    out = output_dir / f"{output_prefix}.json"
    _atomic_write(out, json.dumps(rows, ensure_ascii=False, indent=2))
    _atomic_write(output_dir / f"{output_prefix}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summary = {"num_videos": len({r["video_id"] for r in rows}), "num_dialogues": len(rows),
               "num_turns": sum(r["num_turns"] for r in rows)}
    _atomic_write(output_dir / f"{output_prefix}_summary.json", json.dumps(summary, indent=2))
    print(f"[OK] {out}: {summary['num_dialogues']} dialogues, {summary['num_turns']} turns, {summary['num_videos']} videos")
    return out


def run_collection(input_dir: Path, output_dir: Path, output_prefix: str = DEFAULT_PREFIX,
                   video_ids: Optional[Iterable[str]] = None, all_runs: bool = False,
                   strict_layout: bool = False) -> List[Dict[str, Any]]:
    """Collect every video under input_dir and write the dataset files. Returns the rows."""
    if strict_layout and Path(input_dir).name != "mcts_logs":
        raise SystemExit(f"Expected an mcts_logs directory, got {input_dir}")
    runs = find_runs(Path(input_dir), video_ids)
    if not runs:
        raise SystemExit(f"No final_results.json found under {input_dir}")
    rows = rows_from_runs(runs, all_runs=all_runs)
    write_outputs(rows, Path(output_dir), output_prefix)
    return rows


@contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def merge_video_into_dataset(input_dir: Path, output_dir: Path, video_id: str,
                             output_prefix: str = DEFAULT_PREFIX, all_runs: bool = False,
                             strict_layout: bool = False) -> List[Dict[str, Any]]:
    """Replace one video's rows in the shared dataset files (safe for parallel pipeline workers)."""
    runs = find_runs(Path(input_dir), [video_id])
    if not runs:
        raise SystemExit(f"No final_results.json for video_id={video_id} under {input_dir}")
    new_rows = rows_from_runs(runs, all_runs=all_runs)
    if not new_rows:
        print(f"[WARN] video_id={video_id}: no valid selected dialogue; dataset left unchanged.")
        return []
    output_dir = Path(output_dir)
    with _file_lock(output_dir / f".{output_prefix}.lock"):
        master = output_dir / f"{output_prefix}.json"
        existing = []
        if master.exists():
            existing = json.loads(master.read_text(encoding="utf-8") or "[]")
        kept = [r for r in existing if str(r.get("video_id")) != str(video_id)]
        write_outputs(kept + new_rows, output_dir, output_prefix)
    return new_rows


def parse_args() -> argparse.Namespace:
    base = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", type=Path, default=base / "work" / "construction" / "mcts_logs",
                   help="Directory with <video_id>/**/final_results.json")
    p.add_argument("--output-dir", type=Path, default=base / "work" / "construction" / "dataset")
    p.add_argument("--output-prefix", default=DEFAULT_PREFIX)
    p.add_argument("--video-id", action="append", default=None, help="Only these video ids (repeatable)")
    p.add_argument("--all-runs", action="store_true", help="Keep every run of a video instead of the most recent one")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_collection(args.input_dir, args.output_dir, args.output_prefix, video_ids=args.video_id, all_runs=args.all_runs)


if __name__ == "__main__":
    main()
