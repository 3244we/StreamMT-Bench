<div align="center">

# StreamMT-Bench: Benchmarking Multi-Turn Multimodal Dialogue over Long-Horizon Video Streams

Junhao Chen<sup>1</sup>, Bowen Wang<sup>1,&dagger;</sup>, Zhiqian Yang<sup>1</sup>, Yupei Guo<sup>1</sup>, Misato Naito<sup>2</sup>, Ken Miyamoto<sup>2</sup>, Shotaro Miwa<sup>3</sup>, Yuta Nakashima<sup>1</sup>

<sup>1</sup>The University of Osaka &nbsp; <sup>2</sup>Mitsubishi Electric Corporation &nbsp; <sup>3</sup>AIST &nbsp; <sup>&dagger;</sup>Corresponding author

<a href="https://arxiv.org/abs/2612.12526"><img src="https://img.shields.io/badge/arXiv-2612.12526-b31b1b.svg" alt="arXiv"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-blue.svg" alt="Code license"></a>
<a href="data/LICENSE"><img src="https://img.shields.io/badge/annotations-CC%20BY--NC%204.0-lightgrey.svg" alt="Data license"></a>

</div>

<p align="center"><img src="assets/overview.png" width="100%" alt="StreamMT-Bench overview"></p>

Multimodal assistants are expected to follow ongoing activities and respond to questions as visual and spoken
information unfolds. **StreamMT-Bench** evaluates **multi-turn, long-form question answering over long video streams**.
Timestamped dialogues are constructed by Monte Carlo tree search over a video event graph, balancing conversational
quality and temporal coverage. At each question timestamp a model may only use the visual and spoken content observed
so far plus the preceding dialogue, with its **own** earlier answers as history. Answers are scored with atomic-fact
recall, precision and F1, and responsiveness with request processing delay (RPD).

| Split | Dialogues | Turns | Videos |
|---|---:|---:|---:|
| Main (vision + speech) | 817 | 3,286 | 548 |
| Visual-only | 906 | 3,408 | 558 |

This repository contains:

- the benchmark annotations and the list of source videos (`data/`),
- scripts that download exactly the videos we use from the nine public source datasets (`scripts/download/`, `DATASETS.md`),
- the full dataset-construction pipeline: ASR, video event graph, MCTS dialogue search and dialogue selection (`construction/`),
- inference code and configurations for all 47 experiments in the paper (`evaluation/run_inference.py`, `evaluation/configs/`),
- atomic-fact scoring (recall / precision / F1) and response-delay (RPD) aggregation (`evaluation/scoring/`).

No video is redistributed; see `DATASETS.md` for access terms of each source.

## Layout

```
StreamMT-Bench/
├── README.md                     this file
├── LICENSE                       MIT (code)
├── DATASETS.md                   per-source download instructions and licenses
├── assets/                       README figure
├── data/
│   ├── streammt_bench.json               main split: 817 dialogues, 3,286 turns, 548 videos (> 20 min)
│   ├── streammt_bench_visual_only.json   visual-only split: 906 dialogues, 3,408 turns, 558 videos
│   ├── video_manifest.json               706 source videos (source, fetch key, canonical path, duration)
│   ├── gt_atomic_facts/                  reference-answer atomic facts used for scoring
│   └── LICENSE                           CC BY-NC 4.0 (annotations)
├── scripts/
│   ├── run_all.sh                end-to-end driver (download -> ASR -> [construction] -> inference -> scoring -> tables)
│   └── download/                 per-source downloaders, select / map / verify utilities
├── construction/                 dataset construction pipeline (see construction/README.md)
│   ├── run_asr.py                Whisper-turbo ASR (shared with evaluation)
│   ├── run_construction.py       full pipeline entry point (--visual-only for the visual-only variant)
│   └── mcts_dialogue_generation/ event-graph MCTS dialogue search
└── evaluation/
    ├── run_inference.py          launch one or all experiments from configs/<KEY>.json
    ├── configs/                  47 experiment configurations (paper keys)
    ├── inference/                vendored runners: Uniform, StreamChat, ReKV, STC-ReKV, Response-G1, VST, offline Uniform
    ├── third_party/              fetch script for upstream code that is not redistributed
    ├── scoring/                  run_scoring.py, aggregate_results.py
    ├── README_inference.md
    └── README_scoring.md
```

Runtime outputs go to `work/` (video map, ASR, construction outputs, predictions, scores) and videos to `videos/`;
both are created on demand and are not part of the release.

## Benchmark format

Each dialogue in `data/streammt_bench*.json`:

```json
{
  "id": "0017zNe7obo__d02",
  "video_id": "0017zNe7obo",
  "video_duration": 2442.0,
  "num_turns": 3,
  "dialogue": [{"turn": 1, "q": "...", "a": "...", "timestamp": 445.22}, "..."]
}
```

`timestamp` is the video time (seconds) at which the question is asked. A model answering turn *t* may only access the
video up to `timestamp` and the previous turns' questions together with **its own** previous answers.

## Quick start

```bash
# 0. Environments: see construction/requirements.txt, evaluation/inference/requirements-*.txt
#    and evaluation/README_inference.md (a main env, a Gemma overlay and a separate env for LongVA).

# 1. Videos (about 167 GB for both splits; 132 GB for the main split only)
bash scripts/download/download_all.sh --videos-root videos --split all
python scripts/download/build_video_map.py --videos-root videos --split all --output work/video_map.json
python scripts/download/verify_videos.py  --videos-root videos --split all --video-map work/video_map.json

# 2. ASR transcripts (Whisper turbo), used by construction and by the ASR-based experiments
python construction/run_asr.py --video-map work/video_map.json --asr-dir work/asr

# 3. Response-G1 and VST experiments import upstream code fetched at pinned commits
#    (scripts/run_all.sh does this automatically)
bash evaluation/third_party/fetch_third_party.sh

# 4. Evaluate one experiment
python evaluation/run_inference.py --experiment base_streamchat_qwen35 \
    --video-map work/video_map.json --asr-dir work/asr \
    --output-dir work/eval/predictions/base_streamchat_qwen35
mkdir -p work/eval && cp data/gt_atomic_facts/*.jsonl work/eval/
python evaluation/scoring/run_scoring.py --experiment base_streamchat_qwen35 \
    --dataset data/streammt_bench.json \
    --predictions work/eval/predictions/base_streamchat_qwen35/predictions.jsonl \
    --output-dir work/eval/scores/base_streamchat_qwen35

# 5. Tables for everything scored so far
python evaluation/scoring/aggregate_results.py --scores-dir work/eval/scores \
    --dataset data/streammt_bench.json --dataset data/streammt_bench_visual_only.json
```

Or run everything with one command (each stage can be selected with `STAGES`):

```bash
GPUS=0,1 bash scripts/run_all.sh                         # download, ASR, all 47 experiments, scoring, tables
STAGES="infer score aggregate" EXPERIMENTS="base_uniform_qwen35" bash scripts/run_all.sh
STAGES="construct" GPUS=0,1,2,3 bash scripts/run_all.sh  # rebuild the dialogues from scratch
```

## Experiments

`python evaluation/run_inference.py --list` prints all 47 experiment keys. They follow the paper's tables:

| Group | Keys |
|---|---|
| Main results (Qwen3.5-9B / Qwen3.8-27B / Gemma4-12B, others) | `base_{uniform,rekv,stc,response,streamchat}_{qwen35,gemma4}`, `qwen38_{uniform,rekv,stc,response,streamchat}`, `base_streamchat_longva`, `base_vst_asr` |
| Context capacity (8K / 16K) | `len_{uniform,streamchat}_{qwen35,gemma4}_{8192,16384}` |
| Modality | `modal_uniform_{asr_only,visual_only,text_only}`, `modal_streamchat_{asr_only,visual_only}` |
| Dialogue history | `{uniform,streamchat}_{qwen35,qwen38}_{self_none,gt_selective,none_none}` |
| Streaming vs. offline | `offline_uniform_{qwen35,gemma4,qwen38}_fullvideo` |
| Visual-only split | `nospeech_{uniform,streamchat}_qwen35` |

All experiments use a 4,096-token evidence budget (except the context-capacity group), the model's own previous answers
as history (except the history group) and selective history management. Details are in `evaluation/README_inference.md`.

## Metrics

- **Recall / Precision / F1.** Reference answers and model answers are decomposed into atomic facts by Qwen3.5-9B
  (thinking off, greedy). Entailment is judged in both directions. Facts are pooled over the turns of a dialogue, F1
  is computed per dialogue, and all three metrics are averaged over dialogues with equal weight. Empty or failed answers
  contribute zero entailed facts.
- **RPD (request processing delay).** Time from the arrival of a question to the first token of the final answer.
  It is computed with the same rule for every method from the stage timings recorded during inference: one
  sequential worker; background work for the current stream segment (frame processing, memory updates) can start
  when the segment starts and delays the answer if it is unfinished when the question arrives; a question never
  arrives before the previous answer is complete; question-time work (context management, ASR loading, evidence
  preparation) and answer prefill are counted. RPD is averaged over all turns with a recorded timing.

The reference-answer atomic facts in `data/gt_atomic_facts/` can be copied to `work/eval/` to skip the reference
decomposition step; `run_scoring.py --stage gt` recomputes them. See `evaluation/README_scoring.md`.

## Rebuilding the dataset

`construction/run_construction.py` runs the full pipeline described in the paper for each video: ASR, windowed
multimodal segment descriptions, LLM event merging, triple extraction and key-entity selection, the video event graph,
MCTS dialogue search (100 iterations per video, reward `J = 0.7 J_qual + 0.3 J_time`) and selection of the valid
dialogues tied for the highest reward. `--visual-only` builds the visual-only variant (speech is used for segmentation
only). All LLM roles default to Qwen3.5-27B. Decoding is greedy and the search is seeded, but model outputs still
depend on GPU kernels, numerical precision and library versions, and small differences propagate through the search, so a
rebuilt dataset will not be identical to the files in `data/`; use the files in `data/` for evaluation. See `construction/README.md` for hardware requirements and resuming.

## Hardware

- Construction: one Qwen3.5-27B instance per video job (about 80 GB of GPU memory, e.g. 2 x 48 GB with `--gpus-per-job 2`).
- Inference: 9B/12B/7B experiments run on one 48 GB GPU; Qwen3.8-27B experiments need two.
- Scoring: Qwen3.5-9B on one GPU; `--stage score` needs no GPU.

## License and third-party code

- **Code** written for StreamMT-Bench: MIT (`LICENSE`).
- **Annotations** (`data/`): CC BY-NC 4.0, for research use (`data/LICENSE`).
- **Videos** are not redistributed and remain under the terms of their source datasets (`DATASETS.md`).
- **Vendored third-party code** keeps its original license: StreamChat (MIT, `evaluation/inference/streamchat/LICENSE`) and
  STC (Apache-2.0, `evaluation/inference/stc_repo/LICENSE` and `NOTICE`). Code that we cannot redistribute
  (Response-G1, VST) is fetched by `evaluation/third_party/fetch_third_party.sh` at pinned commits. Provenance is listed
  in `evaluation/third_party/README.md`.

We thank the authors of StreamChat, ReKV, STC, Response-G1, VST, Whisper and the nine source video datasets for
releasing their work.

## Citation

```bibtex
@article{chen2026streammtbench,
  title   = {StreamMT-Bench: Benchmarking Multi-Turn Multimodal Dialogue over Long-Horizon Video Streams},
  author  = {Chen, Junhao and Wang, Bowen and Yang, Zhiqian and Guo, Yupei and Naito, Misato and Miyamoto, Ken and Miwa, Shotaro and Nakashima, Yuta},
  journal = {arXiv preprint arXiv:2612.12526},
  year    = {2026}
}
```
