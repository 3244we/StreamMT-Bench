# StreamMT-Bench scoring

This directory scores model answers on StreamMT-Bench with atomic-fact recall,
precision and F1 and reports the request processing delay (RPD).
All commands below are run from the package root.

```
evaluation/scoring/
  run_scoring.py               score one experiment -> per-turn / per-dialogue metrics + summary.json
  aggregate_results.py         collect all experiments into result tables (CSV + Markdown)
  prompts/decompose.txt              atomic-fact decomposition prompt
  prompts/is_entails_json_no_think.txt  entailment prompt
  streammt_eval/               library code (judge, caching, parsing, aggregation, RPD timing)
```

## Requirements

Python >= 3.10. Scoring with `--stage score` and `aggregate_results.py` only
need the standard library. Running the judge needs `torch`, `transformers` (a
version that supports Qwen3.5) and `accelerate`, plus one GPU with roughly
24 GB of memory for Qwen3.5-9B in bf16.

## Judge and protocol

* **Judge model:** `Qwen/Qwen3.5-9B` (`--judge-model`), chat template with thinking
  disabled, greedy decoding, `max_new_tokens = 512`.
* **Decomposition:** each reference answer and each model answer is split into
  self-contained atomic facts with `prompts/decompose.txt`. Reasoning blocks
  (`<think>...</think>` etc.) are stripped from model answers first. If the judge
  returns no fact for a non-empty model answer, the decomposition is retried once
  with an instruction to extract literal statements.
* **Entailment (both directions)** with `prompts/is_entails_json_no_think.txt`:
  * recall: every reference fact is judged against the model answer;
  * precision: every model-answer fact is judged against the reference answer.
* **Aggregation:**
  * facts are pooled over the turns of a dialogue:
    R = (entailed reference facts) / (reference facts),
    P = (entailed model facts) / (model facts), F1 = 2PR / (P + R)
    (each 0 when its denominator is 0);
  * R, P and F1 are averaged over dialogues with equal weight;
  * failed or empty answers count as zero entailed facts (their reference facts
    still count). This covers empty answers, answers with no extractable factual
    statement, and dialogues listed in the runner's `skipped.json` because the model
    kept returning empty answers;
  * technical gaps (missing predictions, failed judge calls) are **never**
    zero-filled: the dialogue is marked `pending` and the benchmark score is
    withheld until the gap is filled (re-running resumes automatically).

## Request processing delay (RPD)

RPD of a turn is the time from the arrival of the question to the first token of
the final answer (thinking tokens, if any, are not answer tokens). It is computed by
`streammt_eval/timing.py` from the raw stage timings that every runner records per
turn, with the same rule for every method: one sequential virtual clock per
dialogue, i.e. a single worker that executes all stream processing, memory updates,
context management and answer generation one after another.

Stage timings read from each prediction turn (seconds):

| field | stage |
|---|---|
| `timestamp` | question time in the video (falls back to `segment_end` / `question_timestamp`) |
| `stream_interval_sec` | length of the stream segment that ends at the question time |
| `pre_question_compute_sec` | background work for that segment (frame processing + memory updates; if absent, `video_processing_sec + memory_update_sec`) |
| `asr_load_sec`, `context_management_sec`, `inference_before_answer_sec`, `question_time_video_processing_sec` | work done after the question arrives, before answer generation |
| `answer_first_token_sec` / `answer_full_generate_sec` | answer generation up to the first answer token / in total |
| `post_answer_memory_update_sec` | memory updates after the answer |

Rule, for turn k of a dialogue (turns in dialogue order):

```
arrival_k = max(timestamp_k, answer_done_{k-1})          # a question never arrives before the previous answer is complete
ready_k   = max(timestamp_k - stream_interval_k, busy_until) + background_k
start_k   = max(arrival_k, ready_k)
RPD_k     = (start_k - arrival_k) + question_time_work_k + answer_first_token_k
answer_done_k = start_k + question_time_work_k + answer_full_generate_k
busy_until    = answer_done_k + post_answer_memory_update_k
```

Background work for a segment may start when the segment starts or when the worker
becomes free, whichever is later; any part of it not finished when the question
arrives delays the answer. Methods that sample their evidence only after the
question (Uniform, offline Uniform, Response-G1; identified by the turn's
`evidence_prepared_after_question` flag or, without it, by a `sample_start` or
`scene_graph_generation_sec` field) have no background work: their evidence
preparation is question-time work, either inside `inference_before_answer_sec`
(Uniform) or recorded as `question_time_video_processing_sec` (Response-G1, whose
answer frames are sampled over the whole prefix up to the question time).

The reported RPD (`rpd_sec`) is the mean over all turns with a recorded
`answer_first_token_sec`; turns without it are not imputed (the clock still
advances).

## Running

### 1. Reference facts (once per split)

Reference-answer facts do not depend on the model, so they are computed once per
split and cached in `work/eval/gt_atomic_facts_<split>.jsonl`, where `<split>` is the
file name of the benchmark split without `.json`. Every experiment then reuses
the cache.

The reference atomic facts of both splits are released in `data/gt_atomic_facts/`.
Copying them to `work/eval/` skips the reference decomposition:

```bash
mkdir -p work/eval && cp data/gt_atomic_facts/gt_atomic_facts_*.jsonl work/eval/
```

To recompute them instead, run the `gt` stage up front (this avoids several jobs
decomposing the same answers at the same time):

```bash
python evaluation/scoring/run_scoring.py --stage gt \
    --dataset data/streammt_bench.json \
    --gt-cache work/eval/gt_atomic_facts_streammt_bench.jsonl
```

### 2. Score an experiment

```bash
KEY=base_streamchat_qwen35
python evaluation/scoring/run_scoring.py \
    --experiment $KEY \
    --dataset data/streammt_bench.json \
    --predictions work/eval/predictions/$KEY/predictions.jsonl \
    --output-dir work/eval/scores/$KEY
```

`--gt-cache` defaults to `<output-dir>/../../gt_atomic_facts_<split>.jsonl`, i.e.
`work/eval/gt_atomic_facts_streammt_bench.jsonl` for the layout above. For the
visual-only split, pass `--dataset data/streammt_bench_visual_only.json`; it gets
its own cache file automatically.

Useful options:

| option | meaning |
|---|---|
| `--stage {all,gt,judge,score}` | `all` (default) = judge then score; `score` only aggregates cached records (CPU, no model) |
| `--judge-model` | HF model id or local path (default `Qwen/Qwen3.5-9B`) |
| `--device-map` | e.g. `auto` (default) or `cuda:0` |
| `--local-files-only` | load the judge from the local HF cache only |
| `--num-shards N --shard-index i` | split the judge work over N processes (e.g. one per GPU); then run `--stage score` once |
| `--skipped PATH` | runner `skipped.json` (default: next to `--predictions`) |
| `--max-passes` | retry passes over failed judge calls (default 3) |

Sharded example on 4 GPUs:

```bash
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python evaluation/scoring/run_scoring.py --stage judge \
      --num-shards 4 --shard-index $i --experiment $KEY --dataset data/streammt_bench.json \
      --predictions work/eval/predictions/$KEY/predictions.jsonl --output-dir work/eval/scores/$KEY &
done; wait
python evaluation/scoring/run_scoring.py --stage score --experiment $KEY --dataset data/streammt_bench.json \
    --predictions work/eval/predictions/$KEY/predictions.jsonl --output-dir work/eval/scores/$KEY
```

All judge outputs are appended to JSONL files as they are produced. Each cached
record stores the exact text it was computed from (question, reference answer,
cleaned model answer, fact), and is reused only when that text still matches.
An interrupted or partially failed run can therefore be restarted with the
same command. If the predictions change, only the affected turns are judged
again.

### 3. Tables

```bash
python evaluation/scoring/aggregate_results.py --scores-dir work/eval/scores \
    --dataset data/streammt_bench.json --dataset data/streammt_bench_visual_only.json \
    [--min-duration 1200]
```

This writes `work/eval/scores/results_table.csv` and `results_table.md` and prints
the Markdown. Rows are grouped by experiment family (main results, context capacity,
modality, dialogue history, streaming vs. offline, visual-only split). Unknown
experiment keys are listed under "Other experiments". `--min-duration` keeps only
dialogues whose video is strictly longer than the given number of seconds (the
released splits already contain only videos longer than 20 minutes).
R/P/F1 are shown in percent after rounding the fraction to four decimals.

## Inputs

* Benchmark split: a JSON list of dialogues
  `{"id", "video_id", "video_duration", "dialogue": [{"turn", "q", "a", "timestamp"}, ...]}`.
  The questions and reference answers always come from this file.
* Predictions: JSONL with one record per dialogue,
  `{"dataset_id": ..., "turns": [{"turn", "question", "reference_answer", "prediction",
  "timestamp", <stage timings, see RPD above>, ...}, ...]}`, as written by the inference runners.
  If `question` / `reference_answer` are present, they must equal the benchmark text
  (use `--allow-text-mismatch` to override). Dialogues not in the split are ignored
  and counted in `input_audit`.

## Outputs (`work/eval/scores/<KEY>/`)

| file | content |
|---|---|
| `summary.json` | `recall`, `precision`, `f1` (fractions), `rpd_sec`, observed timing counts, `num_dialogues`, `num_turns`, `quality_complete`, `num_pending_dialogues`, `pending_reasons`, `audit` (e.g. `model_failure_turns`), judge settings, prompt hashes, input hashes |
| `per_dialogue_metrics.jsonl` | per dialogue: pooled fact counts, `recall`, `precision`, `f1`, `video_duration`, timing sums and counts |
| `per_turn_metrics.jsonl` | per turn: fact counts, entailed counts, status (`ok`, `model_failure`, `pending`), timing |
| `intermediate/pred_atomic_facts.jsonl` | model-answer facts (with raw judge output) |
| `intermediate/recall_entailment_judgments.jsonl` | reference fact vs. model answer judgments |
| `intermediate/precision_entailment_judgments.jsonl` | model fact vs. reference answer judgments |
| `logs/` | run logs |

`run_scoring.py` exits with status 1 when the score is withheld because some turns
are still pending; `summary.json` lists the reasons.
