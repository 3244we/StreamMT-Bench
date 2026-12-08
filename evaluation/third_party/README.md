# Third-party code used by the inference runners

The inference programs live in `evaluation/inference/`. Upstream code adapted for
StreamMT-Bench, and code written for it, is **vendored** there (small, pure Python, no weights).
Two upstream repositories that are used **unmodified** are **cloned** into this directory at
pinned commits:

```bash
bash evaluation/third_party/fetch_third_party.sh
```

| Component | Upstream | Commit | How it is used | Status in this package |
|---|---|---|---|---|
| StreamChat (ICLR 2025) | https://github.com/hmxiong/StreamChat | `f8bcd22ef68cb69f59bcae29ed9fe93f75c077be` | Uniform, StreamChat, offline Uniform runners; Gemma 4 / Qwen3.5 / LongVA backends | **Vendored** in `inference/streamchat/` (MIT, `LICENSE` included). Only the import closure of the runners is included. Upstream files adapted for StreamMT-Bench (streaming replay, multi-turn history, timing instrumentation, additional backends): `inference_streaming_longva_v2.py`, `utiles.py`, `longva/conversation.py`, `longva/model/multimodal_resampler/qformer.py`, `memory_bank/{memory_utils,prompt_utils,summarize_memory}.py`. New files: `model_backends.py` (Qwen3.5/3.8, Gemma 4, LongVA backends) and `multiturn_dialogue_inference/infer_multiturn_dialogues.py` (multi-turn benchmark runner). |
| ReKV (ICLR 2025) | https://github.com/Becomebright/ReKV | `1fd9a3dbf5dbff7f27069ae2f4463674c495e830` | ReKV / STC-ReKV / Response-G1 helpers | **Not needed.** The ReKV runners are a re-implementation for Qwen3.5/3.8 and Gemma 4 (`inference/rekv_kv/`, `inference/rekv_fair/`). Two helper modules written for the ReKV code layout are vendored in `inference/rekv/multiturn_dialogue_inference/`; their optional import of upstream `video_qa.base` (ReKV's LLaVA-OneVision/LongVA models) is not available and is skipped. |
| STC (CVPR 2026) | https://github.com/lern-to-write/STC | not recorded (snapshot without `.git`) | STC-Cacher / STC-Pruner for STC-ReKV | **Vendored** in `inference/stc_repo/stc/` (Apache-2.0, see `inference/stc_repo/NOTICE`), including `integrations/qwen35_vl.py`, written for StreamMT-Bench. |
| Response-G1 | https://github.com/PolyX-Research/Response-G1 | `5af0abe438155d33aba69ca59f25b8b3ea9b81d7` | `response_graph/Scene_Graph.py` (scene-graph prompt and helpers) | **Cloned** to `third_party/Response-G1` (no license file upstream, so it is not redistributed). Override with `RESPONSE_G1_ROOT`. The StreamMT-Bench adaptation of its reactive pipeline is `inference/response_g1/infer_response_g1.py`. |
| VST | https://github.com/1ranGuan/VST | `4197faf1f61d383185c1974b271e258de8f63913` | `VST-SFT/streaming_vlm/livecc_utils/src` (`livecc_utils` video reader / generation patches) | **Cloned** to `third_party/VST` (unmodified). Override with `VST_LIVECC_SRC`. The streaming-thinking runner is in `inference/vst/`. |

Other vendored pieces written for this project:

| Path | Purpose |
|---|---|
| `inference/rekv_kv/` | ReKV runners: Qwen3.5/3.8 hybrid-KV ReKV, Qwen STC-ReKV, Gemma 4 ReKV (retrieved KV injected into full-attention layers). |
| `inference/gemma_stc_rekv/` | Gemma 4 STC-ReKV: visual and audio STC-Pruner on top of the Gemma 4 ReKV runner (STC-Cacher is not applicable to the encoder-free Gemma 4 12B vision embedder). |
| `inference/rekv_fair/` | Frame/audio sampling and Gemma 4 / Qwen3.5 direct helpers shared by the ReKV-family and Response-G1 runners. |
| `inference/offline_fullvideo/` | Offline (full-video) Uniform runner. |
| `inference/vst/` | VST-7B question-independent streaming-thinking runner (+ budget policy and the shared VST multi-turn helpers). |
| `inference/shims/stubs/` | Import stubs for `openai` and `sentence_transformers` (only `util.cos_sim`); the runners never call OpenAI and embed text with a mean-pooling Hugging Face encoder. |
| `inference/shims/langchain_shim/` | Minimal `langchain` 0.0.142 API used by StreamChat's memory bank (FAISS-compatible L2 index with a NumPy fallback, document loader, splitters). |
| `inference/shims/hf_compat/`, `inference/shims/pydantic_compat/` | `sitecustomize.py` compatibility patches (names removed from newer `huggingface_hub` / `transformers`; pydantic-v2 `root_validator`). |

The model checkpoints are downloaded from the Hugging Face Hub by their IDs (see the
`models` field of each `evaluation/configs/<KEY>.json`); nothing is vendored.
