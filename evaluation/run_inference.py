#!/usr/bin/env python3
"""Run one (or all) StreamMT-Bench inference experiments from evaluation/configs/<KEY>.json.

Each config names a runner (an inference program under evaluation/inference/),
its argparse values, its environment variables, and the Hugging Face checkpoints
it uses. This launcher

  1. resolves placeholders ({dataset}, {video_map}, {asr_dir}, {output_root}, {cache_dir},
     {models.<role>}, ...) from the command line,
  2. builds PYTHONPATH (vendored code + compatibility shims) and the environment,
  3. starts the runner in a subprocess that injects the config values as argparse
     defaults (every parser dest present in the config gets that value as its default,
     required=False, and the parser is called with an empty argv), then executes the
     runner as __main__.

The result is <output-dir>/predictions.jsonl (one JSON record per dialogue).

Examples:
  python evaluation/run_inference.py --list
  python evaluation/run_inference.py --experiment base_uniform_qwen35 \\
      --video-map work/video_map.json --asr-dir work/asr \\
      --output-dir work/eval/predictions/base_uniform_qwen35 --dry-run
  python evaluation/run_inference.py --experiment all --video-map work/video_map.json --asr-dir work/asr
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

EVAL_DIR = Path(__file__).resolve().parent
PKG_ROOT = EVAL_DIR.parent
CONFIG_DIR = EVAL_DIR / "configs"
INFERENCE_DIR = EVAL_DIR / "inference"
THIRD_PARTY_DIR = EVAL_DIR / "third_party"

RUNNERS = {
    "streamchat": INFERENCE_DIR / "streamchat" / "multiturn_dialogue_inference" / "infer_multiturn_dialogues.py",
    "offline_fullvideo": INFERENCE_DIR / "offline_fullvideo" / "infer_multiturn_dialogues_fullvideo.py",
    "rekv_qwen": INFERENCE_DIR / "rekv_kv" / "infer_qwen35_rekv.py",
    "stc_rekv_qwen": INFERENCE_DIR / "rekv_kv" / "infer_qwen35_rekv_stc.py",
    "rekv_gemma": INFERENCE_DIR / "rekv_kv" / "infer_gemma4_rekv_kv.py",
    "stc_rekv_gemma": INFERENCE_DIR / "gemma_stc_rekv" / "infer_gemma4_rekv_stc.py",
    "response_g1": INFERENCE_DIR / "response_g1" / "infer_response_g1.py",
    "vst": INFERENCE_DIR / "vst" / "run_vst_streaming_thinking.py",
}
DATASETS = {
    "main": PKG_ROOT / "data" / "streammt_bench.json",
    "visual_only": PKG_ROOT / "data" / "streammt_bench_visual_only.json",
}
# Interpreter per environment profile (see README_inference.md). The Gemma 4 profile is the
# main environment with a newer transformers; LongVA needs its own environment.
PYTHON_ENV_VARS = {
    "qwen": "STREAMMT_PYTHON_QWEN",
    "gemma": "STREAMMT_PYTHON_GEMMA",
    "longva": "STREAMMT_PYTHON_LONGVA",
}
EXTRA_PATH_ENV_VARS = {
    "qwen": "STREAMMT_EXTRA_PYTHONPATH_QWEN",
    "gemma": "STREAMMT_EXTRA_PYTHONPATH_GEMMA",
    "longva": "STREAMMT_EXTRA_PYTHONPATH_LONGVA",
}
PLACEHOLDER = re.compile(r"^\{([A-Za-z_][A-Za-z0-9_.]*)\}$")


def default_cache_dir() -> Path:
    return Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()


def list_experiments() -> List[str]:
    return sorted(p.stem for p in CONFIG_DIR.glob("*.json"))


def load_config(key: str) -> Dict[str, Any]:
    path = CONFIG_DIR / f"{key}.json"
    if not path.is_file():
        raise SystemExit(f"Unknown experiment {key!r}; use --list to see the {len(list_experiments())} experiments.")
    return json.loads(path.read_text(encoding="utf-8"))


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def record_id(record: Dict[str, Any]) -> str:
    return str(record.get("dataset_id") or record.get("id"))


def parse_shard(text: Optional[str]) -> Optional[Tuple[int, int]]:
    if not text:
        return None
    match = re.fullmatch(r"(\d+)/(\d+)", text.strip())
    if not match:
        raise SystemExit("--shard must look like i/n, e.g. 0/4")
    index, count = int(match.group(1)), int(match.group(2))
    if count < 1 or not 0 <= index < count:
        raise SystemExit("--shard i/n requires 0 <= i < n")
    return index, count


def shard_tag(shard: Optional[Tuple[int, int]]) -> str:
    return "" if shard is None else f"shard{shard[0]}of{shard[1]}"


def visible_gpu_count(gpus: Optional[str]) -> int:
    if gpus:
        return len([g for g in gpus.split(",") if g.strip()])
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        return len([g for g in env.split(",") if g.strip()])
    return 1


# --------------------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------------------

def resolve_value(value: Any, values: Dict[str, Any]) -> Any:
    if isinstance(value, str):
        match = PLACEHOLDER.match(value)
        if match:
            name = match.group(1)
            if name not in values:
                raise SystemExit(f"Unresolved placeholder {value}")
            return values[name]
    return value


def livecc_src() -> str:
    """livecc_utils from the upstream VST repository (cloned by third_party/fetch_third_party.sh)."""
    return os.environ.get("VST_LIVECC_SRC",
                          str(THIRD_PARTY_DIR / "VST" / "VST-SFT" / "streaming_vlm" / "livecc_utils" / "src"))


def build_pythonpath(cfg: Dict[str, Any], runner: Path) -> List[str]:
    """PYTHONPATH for the runner: optional extra paths, vendored code, then compatibility shims."""
    profile = cfg["env_profile"]
    shims = INFERENCE_DIR / "shims"
    paths: List[str] = []
    extra = os.environ.get(EXTRA_PATH_ENV_VARS[profile], "")
    paths += [p for p in extra.split(os.pathsep) if p]
    if cfg["runner"] == "vst":
        paths.append(livecc_src())
    if profile == "gemma":
        # Its sitecustomize (pydantic-v2 root_validator compatibility) must come first.
        paths.append(str(shims / "pydantic_compat"))
    paths += [
        str(shims / "stubs"),
        str(INFERENCE_DIR / "streamchat"),
        str(INFERENCE_DIR / "streamchat" / "memory_bank"),
        str(runner.parent),
        str(INFERENCE_DIR / "rekv_fair"),
        str(shims / "langchain_shim"),
        str(shims / "hf_compat"),
    ]
    return paths


def resolve(cfg: Dict[str, Any], a: argparse.Namespace, output_dir: Path,
            shard: Optional[Tuple[int, int]]) -> Dict[str, Any]:
    runner = RUNNERS[cfg["runner"]]
    models = dict(cfg.get("models", {}))
    for item in a.model or []:
        role, _, value = item.partition("=")
        if role not in models or not value:
            raise SystemExit(f"--model expects ROLE=PATH_OR_ID with ROLE in {sorted(models)}")
        models[role] = value
    dataset_src = Path(a.dataset) if a.dataset else DATASETS[cfg["dataset_split"]]
    cache_dir = Path(a.cache_dir).expanduser() if a.cache_dir else default_cache_dir()
    tag = shard_tag(shard)
    inputs_dir = output_dir / "inputs"
    dataset_file = inputs_dir / (f"dataset_{tag}.json" if tag else "dataset.json")
    if cfg["runner"] == "vst":
        run_dir = output_dir / tag if tag else output_dir
        output_root, run_name = run_dir.parent, run_dir.name
    elif tag:
        run_dir = output_dir / tag
        output_root, run_name = output_dir, tag
    else:
        run_dir = output_dir
        output_root, run_name = output_dir.parent, output_dir.name
    values: Dict[str, Any] = {
        "dataset": str(dataset_file.resolve()),
        "video_root": str(Path(a.video_root).expanduser().resolve()),
        "video_map": str(Path(a.video_map).expanduser().resolve()),
        "asr_dir": str(Path(a.asr_dir).expanduser().resolve()),
        "output_root": str(output_root.resolve()),
        "output_dir": str(run_dir.resolve()),
        "run_name": run_name,
        "cache_dir": str(cache_dir.resolve()),
        "hf_local_files_only": bool(a.offline),
    }
    for role, value in models.items():
        values[f"models.{role}"] = value
    args = {name: resolve_value(value, values) for name, value in cfg["args"].items()}

    env = {k: str(v) for k, v in cfg.get("env", {}).items()}
    env.update(
        HF_HOME=values["cache_dir"],
        HF_HUB_CACHE=str(Path(values["cache_dir"]) / "hub"),
        HUGGINGFACE_HUB_CACHE=str(Path(values["cache_dir"]) / "hub"),
        STREAMMT_PACKAGE_ROOT=str(PKG_ROOT),
        PYTHONPATH=os.pathsep.join(build_pythonpath(cfg, runner)),
    )
    if a.offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    ami = str(Path(a.ami_audio_root).expanduser().resolve())
    env.update(STREAMCHAT_AMI_AUDIO_ROOT=ami, STREAMCHAT_AUDIO_FALLBACK_ROOTS=ami)
    if a.gpus:
        env["CUDA_VISIBLE_DEVICES"] = a.gpus
    if a.max_memory_per_gpu:
        memory = {str(i): a.max_memory_per_gpu for i in range(visible_gpu_count(a.gpus))}
        memory["cpu"] = a.max_memory_cpu
        for name in ("STREAMCHAT_QWEN_MAIN_MAX_MEMORY", "STREAMCHAT_QWEN_MEMORY_MAX_MEMORY", "STREAMCHAT_GEMMA4_MAX_MEMORY"):
            env[name] = json.dumps(memory)
    if cfg["runner"] == "response_g1":
        env.setdefault("RESPONSE_G1_ROOT", os.environ.get("RESPONSE_G1_ROOT", str(THIRD_PARTY_DIR / "Response-G1")))
    python = a.python or os.environ.get(PYTHON_ENV_VARS[cfg["env_profile"]]) or sys.executable
    return dict(
        experiment=cfg["experiment"],
        runner=cfg["runner"],
        program=str(runner),
        python=python,
        dataset_source=str(dataset_src),
        dataset_file=str(dataset_file),
        run_dir=str(run_dir),
        limit=a.limit,
        shard=list(shard) if shard else None,
        args=args,
        env=env,
        models=models,
    )


def materialize_dataset(resolved: Dict[str, Any], shard: Optional[Tuple[int, int]], limit: Optional[int]) -> int:
    rows = read_json(Path(resolved["dataset_source"]))
    if not isinstance(rows, list):
        raise SystemExit(f"Dataset must be a JSON list: {resolved['dataset_source']}")
    if limit is not None:
        rows = rows[:limit]
    if shard is not None:
        rows = rows[shard[0]::shard[1]]
    path = Path(resolved["dataset_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return len(rows)


def check_inputs(resolved: Dict[str, Any]) -> List[str]:
    problems = []
    for name in ("video_map", "precomputed_asr_dir", "video_root"):
        value = resolved["args"].get(name)
        if value and not Path(str(value)).exists():
            problems.append(f"{name} does not exist: {value}")
    if not Path(resolved["dataset_source"]).is_file():
        problems.append(f"dataset does not exist: {resolved['dataset_source']}")
    if resolved["runner"] == "response_g1":
        scene_graph = Path(resolved["env"]["RESPONSE_G1_ROOT"]) / "response_graph" / "Scene_Graph.py"
        if not scene_graph.is_file():
            problems.append(f"Response-G1 checkout missing ({scene_graph}); see evaluation/third_party/README.md")
    if resolved["runner"] == "vst":
        livecc = Path(livecc_src())
        if not (livecc / "livecc_utils").is_dir():
            problems.append(f"livecc_utils missing ({livecc}); see evaluation/third_party/README.md")
    if not Path(resolved["env"]["STREAMCHAT_AMI_AUDIO_ROOT"]).is_dir():
        problems.append("AMI audio root does not exist (AMI meeting videos then have no audio): "
                        + resolved["env"]["STREAMCHAT_AMI_AUDIO_ROOT"])
    return problems


# --------------------------------------------------------------------------------------
# Worker (runs inside the runner's interpreter)
# --------------------------------------------------------------------------------------

def worker(spec_path: str) -> None:
    """Inject config values as argparse defaults and execute the runner as __main__."""
    import runpy

    # Keep evaluation/ (this launcher's directory) off the import path of the runner.
    if sys.path and Path(sys.path[0] or ".").resolve() == EVAL_DIR:
        sys.path.pop(0)
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    cfg = spec["args"]
    original = argparse.ArgumentParser.parse_args

    def parse(parser, args=None, namespace=None):
        for action in parser._actions:
            if action.dest not in cfg:
                continue
            value = cfg[action.dest]
            if value is not None and action.type and not isinstance(value, (list, dict)):
                value = action.type(value)
            action.default = value
            action.required = False
        return original(parser, [], namespace)

    argparse.ArgumentParser.parse_args = parse
    sys.argv = [spec["program"]]
    runpy.run_path(spec["program"], run_name="__main__")


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------

def merge_shards(output_dir: Path, cfg: Dict[str, Any], a: argparse.Namespace, count: int) -> int:
    dataset = Path(a.dataset) if a.dataset else DATASETS[cfg["dataset_split"]]
    order = [str(row["id"]) for row in read_json(dataset)]
    merged: Dict[str, Dict[str, Any]] = {}
    for index in range(count):
        for record in read_jsonl(output_dir / f"shard{index}of{count}" / "predictions.jsonl"):
            merged.setdefault(record_id(record), record)
    rows = [merged[i] for i in order if i in merged]
    target = output_dir / "predictions.jsonl"
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[merge] {len(rows)}/{len(order)} dialogues -> {target}")
    return 0 if len(rows) == len(order) else 1


def run_one(key: str, a: argparse.Namespace) -> int:
    cfg = load_config(key)
    output_dir = Path(a.output_dir) if a.output_dir and a.experiment != "all" else Path(a.output_root) / key
    output_dir = output_dir.expanduser()
    shard = parse_shard(a.shard)
    if a.merge_shards:
        return merge_shards(output_dir, cfg, a, a.merge_shards)
    resolved = resolve(cfg, a, output_dir, shard)
    problems = check_inputs(resolved)
    base_env = {k: v for k, v in resolved["env"].items()}
    command = [resolved["python"], str(Path(__file__).resolve()), "--_worker", "<spec.json>"]
    if a.dry_run:
        print(json.dumps(dict(
            experiment=key, runner=resolved["runner"], program=resolved["program"], python=resolved["python"],
            dataset_source=resolved["dataset_source"], materialized_dataset=resolved["dataset_file"],
            predictions=str(Path(resolved["run_dir"]) / "predictions.jsonl"), limit=a.limit, shard=resolved["shard"],
            models=resolved["models"], env=base_env, args=resolved["args"], command=" ".join(map(shlex.quote, command)),
            warnings=problems,
        ), indent=2, ensure_ascii=False))
        return 0
    for problem in problems:
        print(f"[warning] {problem}", file=sys.stderr)
    count = materialize_dataset(resolved, shard, a.limit)
    run_dir = Path(resolved["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    spec_path = Path(resolved["dataset_file"]).parent / (f"spec_{shard_tag(shard)}.json" if shard else "spec.json")
    spec_path.write_text(json.dumps(dict(program=resolved["program"], args=resolved["args"], experiment=key,
                                         env=base_env, models=resolved["models"]), indent=2, ensure_ascii=False),
                         encoding="utf-8")
    command[-1] = str(spec_path)
    env = dict(os.environ)
    env.update(base_env)
    print(f"[run] {key}: {count} dialogues -> {run_dir / 'predictions.jsonl'}", flush=True)
    code = subprocess.call(command, env=env, cwd=str(PKG_ROOT))
    done = {record_id(r) for r in read_jsonl(run_dir / "predictions.jsonl")}
    print(f"[done] {key}: exit={code}, {len(done)}/{count} dialogues written", flush=True)
    return code if code else (0 if len(done) >= count else 1)


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--_worker":
        worker(sys.argv[2])
        return 0
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="List all experiments and exit.")
    p.add_argument("--experiment", help="Experiment key (configs/<KEY>.json) or 'all'.")
    p.add_argument("--dataset", help="Benchmark JSON (default: data/streammt_bench.json or the visual-only file, per config).")
    p.add_argument("--video-map", default=str(PKG_ROOT / "work" / "video_map.json"), help="{video_id: video path} JSON.")
    p.add_argument("--video-root", default=str(PKG_ROOT / "videos"), help="Fallback video directory for ids missing from the map.")
    p.add_argument("--asr-dir", default=str(PKG_ROOT / "work" / "asr"), help="Directory with <video_id>_transcription.json (Whisper turbo).")
    p.add_argument("--ami-audio-root", default=str(PKG_ROOT / "videos" / "AMI_Corpus" / "audio"),
                   help="AMI meeting audio (<meeting>.wav); AMI videos have no usable audio track.")
    p.add_argument("--output-dir", help="Output directory of one experiment (predictions.jsonl is written here).")
    p.add_argument("--output-root", default=str(PKG_ROOT / "work" / "eval" / "predictions"),
                   help="Used when --output-dir is not given or with --experiment all: <output-root>/<KEY>.")
    p.add_argument("--cache-dir", help="Hugging Face cache root (default: $HF_HOME or ~/.cache/huggingface).")
    p.add_argument("--model", action="append", metavar="ROLE=PATH_OR_ID", help="Override a checkpoint, e.g. main=/ckpt/Qwen3.5-9B.")
    p.add_argument("--offline", action="store_true", help="Load checkpoints from the local cache only (HF_HUB_OFFLINE=1).")
    p.add_argument("--gpus", help="Comma-separated GPU ids (sets CUDA_VISIBLE_DEVICES). 27B models need 2 x 48 GB.")
    p.add_argument("--max-memory-per-gpu", help="Optional accelerate max_memory per visible GPU for StreamChat/Uniform runners, e.g. 43GiB.")
    p.add_argument("--max-memory-cpu", default="128GiB")
    p.add_argument("--python", help="Interpreter for the runner (default: $STREAMMT_PYTHON_<PROFILE> or this interpreter).")
    p.add_argument("--limit", type=int, help="Only the first N dialogues (smoke test).")
    p.add_argument("--shard", help="Run shard i/n of the dialogues into <output-dir>/shard<i>of<n>/.")
    p.add_argument("--merge-shards", type=int, metavar="N", help="Merge N shard outputs into <output-dir>/predictions.jsonl.")
    p.add_argument("--dry-run", action="store_true", help="Print the resolved command, environment and arguments only.")
    a = p.parse_args()
    if a.list:
        for key in list_experiments():
            cfg = load_config(key)
            print(f"{key:36s} {cfg['runner']:18s} {cfg['env_profile']:14s} {cfg['dataset_split']:12s} "
                  f"gpus={cfg['recommended_gpus']}  {cfg['framework']} | {cfg['model_label']} | {cfg['setting']}")
        return 0
    if not a.experiment:
        p.error("--experiment is required (or use --list)")
    keys = list_experiments() if a.experiment == "all" else [a.experiment]
    status = 0
    for key in keys:
        code = run_one(key, a)
        status = status or code
        if code and not a.dry_run:
            print(f"[error] {key} failed (exit {code})", file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())
