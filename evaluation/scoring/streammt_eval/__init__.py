"""Atomic-fact scoring for StreamMT-Bench.

Modules:
    textutil  -- answer cleaning and robust parsing of judge outputs
    jsonio    -- JSON / JSONL helpers (append is process-safe via flock)
    judge     -- local Hugging Face chat model used as the judge (Qwen3.5-9B)
    cache     -- content-aware selection of cached facts and judgments
    samples   -- turn-level samples built from the benchmark + predictions
    pipeline  -- fact decomposition and bidirectional entailment
    metrics   -- benchmark aggregation (pooled within dialogue, equal dialogue weight)
"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROMPT_DIR = PACKAGE_DIR.parent / "prompts"
DECOMPOSE_PROMPT_PATH = PROMPT_DIR / "decompose.txt"
ENTAIL_PROMPT_PATH = PROMPT_DIR / "is_entails_json_no_think.txt"
DEFAULT_JUDGE_MODEL = "Qwen/Qwen3.5-9B"
