# StreamMT-Bench inference

This directory contains the inference code for the StreamMT-Bench experiments:
**47 experiments** (`evaluation/configs/<KEY>.json`), run by 8 runners and one
launcher, `evaluation/run_inference.py`. Each experiment writes
`<output-dir>/predictions.jsonl`, which the scoring code (`evaluation/scoring/`) consumes.

```
evaluation/
  run_inference.py          launcher (list / dry-run / run / shard / merge)
  configs/<KEY>.json        one file per experiment: runner, args, env, models
  inference/                runners and their local (vendored) dependencies (about 2 MB)
  third_party/              provenance + fetch script for two unmodified upstream repos
```

## 1. Inputs

| Input | Default | Produced by |
|---|---|---|
| Benchmark | `data/streammt_bench.json` (817 dialogues); visual-only split `data/streammt_bench_visual_only.json` (906) | released with the package; chosen automatically from the config's `dataset_split` |
| Video map | `work/video_map.json` (`{video_id: absolute video path}`) | `scripts/download/build_video_map.py` |
| ASR | `work/asr/<video_id>_transcription.json` (openai-whisper `turbo` JSON) | ASR step of the data scripts |
| AMI meeting audio | `videos/AMI_Corpus/audio/<meeting>.wav` | `scripts/download/download_ami.py` (AMI videos have no usable audio track; runners that consume audio switch to this file for videos under `AMI_Corpus/videos`) |
| Checkpoints | Hugging Face Hub IDs (downloaded on first use into `--cache-dir`, default `$HF_HOME` or `~/.cache/huggingface`) | — |

Checkpoints used (override any of them with `--model ROLE=PATH_OR_ID`):

| Role | Models |
|---|---|
| `main` | `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.8-27B`, `google/gemma-4-12B-it`, `lmms-lab/LongVA-7B-DPO`, `Catalan258/VST-7B` |
| `text_embedding` (StreamChat/Uniform runner) | `mixedbread-ai/mxbai-colbert-large-v1` |
| `memory_embedding` (StreamChat memory bank) | `sentence-transformers/all-MiniLM-L6-v2` |

## 2. Environments

Two conda environments (Python 3.10) are used, plus a transformers overlay for Gemma 4.
Exact versions are in `inference/requirements-*.txt`.

| Profile (`env_profile` in configs) | Used by | Key versions |
|---|---|---|
| `qwen` (main env) | all Qwen3.5/3.8 experiments, VST-7B | torch 2.10.0+cu128, transformers 5.7.0, huggingface_hub 1.13.0, accelerate 1.11.0, numpy 1.26.4, qwen-vl-utils 0.0.14, decord 0.6.0 — `inference/requirements-main.txt` |
| `gemma` (main env + overlay) | all Gemma 4 experiments | main env with transformers 5.13.1 / huggingface_hub 1.23.0 in front of it — `inference/requirements-gemma-overlay.txt` |
| `longva` (LongVA env) | `base_streamchat_longva` | torch 2.3.1+cu121, transformers 4.37.2, accelerate 0.21.0 — `inference/requirements-longva.txt` (LongVA's Qwen2 code requires transformers 4.x) |

Setup sketch:

```bash
conda create -n streammt python=3.10 -y && conda activate streammt
pip install -r evaluation/inference/requirements-main.txt
pip install --no-deps --target $PWD/work/gemma_overlay -r evaluation/inference/requirements-gemma-overlay.txt
export STREAMMT_EXTRA_PYTHONPATH_GEMMA=$PWD/work/gemma_overlay

conda create -n streammt-longva python=3.10 -y
conda run -n streammt-longva pip install -r evaluation/inference/requirements-longva.txt
export STREAMMT_PYTHON_LONGVA=$(conda run -n streammt-longva which python)

bash evaluation/third_party/fetch_third_party.sh   # Response-G1 and VST helper code
```

The launcher picks the interpreter per profile from `STREAMMT_PYTHON_QWEN`, `STREAMMT_PYTHON_GEMMA`,
`STREAMMT_PYTHON_LONGVA` (default: the interpreter running `run_inference.py`; `--python` overrides),
and prepends `STREAMMT_EXTRA_PYTHONPATH_<QWEN|GEMMA|LONGVA>` to `PYTHONPATH`. `ffmpeg` must be on
`PATH` (or `pip install imageio-ffmpeg`) for audio-clip extraction. Do not install `flash-attn`:
all runners use the default SDPA attention.

## 3. Running

```bash
# list the 47 experiments (runner, env profile, split, GPUs, setting)
python evaluation/run_inference.py --list

# inspect the fully resolved arguments / environment / command without running anything
python evaluation/run_inference.py --experiment base_streamchat_qwen35 --dry-run

# run one experiment
python evaluation/run_inference.py --experiment base_streamchat_qwen35 \
    --video-map work/video_map.json --asr-dir work/asr \
    --output-dir work/eval/predictions/base_streamchat_qwen35 --gpus 0

# smoke test on 2 dialogues
python evaluation/run_inference.py --experiment base_uniform_gemma4 --limit 2 \
    --output-dir work/eval/smoke/base_uniform_gemma4 --gpus 0

# run in 4 parallel shards (one GPU each), then merge
for i in 0 1 2 3; do
  python evaluation/run_inference.py --experiment base_rekv_qwen35 --shard $i/4 --gpus $i &
done; wait
python evaluation/run_inference.py --experiment base_rekv_qwen35 --merge-shards 4

# run all 47 experiments sequentially into work/eval/predictions/<KEY>/
python evaluation/run_inference.py --experiment all --gpus 0,1
```

Useful options: `--cache-dir` (Hugging Face cache), `--offline` (local cache only),
`--ami-audio-root` (default `videos/AMI_Corpus/audio`), `--video-root` (fallback directory for ids missing
from the map), `--max-memory-per-gpu 43GiB` (accelerate `max_memory` for the StreamChat/Uniform
backends). Runs are resumable: re-running the same command skips dialogues already in
`predictions.jsonl`.

How a run works: the launcher copies the selected dialogues to `<output-dir>/inputs/dataset.json`,
writes `<output-dir>/inputs/spec.json` (resolved arguments), and starts
`run_inference.py --_worker spec.json` in the profile's interpreter. The worker installs every
config value as the default of the matching argparse destination of the runner (unknown keys are
ignored, `required` is cleared, the parser receives an empty argv) and executes the runner as
`__main__`.

## 4. Outputs

`<output-dir>/predictions.jsonl`: one JSON object per dialogue with `dataset_id`/`id`, `video_id`,
and `turns` (per turn: `question`, `reference_answer`, `prediction`, `timestamp`, timing fields such
as `context_management_sec`, `answer_generation_sec`, `online_response_sec`,
`answer_first_token_sec`, `answer_full_generate_sec`, plus runner-specific debug fields; the
stage timings used for RPD are listed in `README_scoring.md`). Runners also write
`run_config.json`, `summary.json` and caches (memory bank, audio clips, VST thought traces) next to
it. Score with `evaluation/scoring/run_scoring.py`.

## 5. GPU notes

* 9B / 7B / 12B models: one 48 GB GPU per process (`--gpus 0`).
* **Qwen3.8-27B (12 experiments, `recommended_gpus: 2`)**: two 48 GB GPUs in one process
  (`--gpus 0,1`); the model is placed with `device_map="auto"` (the StreamChat/Uniform runners get
  `main_device_map=memory_device_map=auto`, the ReKV-family and Response-G1 runners always load with
  `device_map="auto"`). A single 80–96 GB GPU also works.
* Shard large experiments with `--shard i/n` (one process per GPU, or per GPU pair for 27B).

## 6. Settings

Each config holds the full run configuration of one experiment: the runner's arguments and the
environment variables it reads (context budgets, StreamChat memory-block caps, Gemma 4 decoding
options, frame batching, ...). Machine-specific values (paths, GPU ids, cache locations) are
placeholders resolved by the launcher. Settings to note:

* **Checkpoints** are loaded by Hugging Face Hub ID; LongVA uses `lmms-lab/LongVA-7B-DPO`. Set
  `--offline` to forbid network access once they are cached.
* **Decoding** is greedy (`temperature=0.0`) in every experiment. In the Gemma 4 Uniform experiments
  (`inference_policy=equal_sample`), the dialogue-history manager call additionally uses repetition
  penalty 1.08, no-repeat-ngram size 4 and `min_new_tokens` 8; the answer call uses plain greedy decoding.
* **Gemma StreamChat** (`base_streamchat_gemma4`, `len_streamchat_gemma4_{8192,16384}`) uses
  700 audio tokens per visual feature (`STREAMCHAT_QWEN_OMNI_AUDIO_TOKENS_PER_VISUAL_FRAME=700`).
* **VST-7B** sets `disable_flash_attn=true` and runs with SDPA attention.
* **Gemma 4 STC-ReKV** (`base_stc_gemma4`) applies the visual and audio STC-Pruner on top of the
  Gemma 4 ReKV runner; STC-Cacher does not apply because the 12B checkpoint has an encoder-free
  vision embedder (the runner records `stc.cacher = not_applicable_encoder_free`).
* The no-speech experiments (`nospeech_*`) disable ASR and audio through their arguments.

Outputs are not guaranteed to be bit-identical across GPU types, CUDA/cuDNN and library versions.
