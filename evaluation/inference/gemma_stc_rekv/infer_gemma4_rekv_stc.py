#!/usr/bin/env python3
"""Gemma4-12B STC-ReKV runner.

The ReKV part is the Gemma4 ReKV runner
(``rekv_kv/infer_gemma4_rekv_kv.py``: same frame/audio sampling, block
layout, KV streaming, per-layer retrieval, answer path and output schema). Only
the STC-ReKV algorithm is added, as the Qwen3.5/3.8 STC-ReKV runner does:

- STC-Cacher on the Gemma4 vision encoder when the checkpoint has one
  (``--stc-cacher-mode auto``). The Gemma4-12B checkpoint used here is
  ``gemma4_unified`` with an encoder-free vision embedder, where the Cacher does
  not apply and is recorded as ``not_applicable_encoder_free``;
- STC-Pruner on each frame's visual soft tokens, down to
  ``--visual-block-tokens`` (replaces the average pooling of the ReKV runner);
- STC-Pruner on each block's audio soft tokens, down to
  ``--audio-tokens-per-block`` (replaces the average pooling as well).

If a frame or clip has fewer tokens than the budget, the ReKV runner's padding
(``resize_token_span``) is kept so block lengths stay the same.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
QUEUES_DIR = SCRIPT_DIR.parent
REKV_KV_DIR = Path(os.environ.get("STREAMMT_REKV_KV_DIR", QUEUES_DIR / "rekv_kv"))
STC_ROOT = Path(os.environ.get("STREAMMT_STC_ROOT", QUEUES_DIR / "stc_repo"))
sys.path[:0] = [str(SCRIPT_DIR), str(REKV_KV_DIR)]
sys.path.append(str(STC_ROOT))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import infer_gemma4_rekv_kv as kvbase  # noqa: E402
from gemma4_stc import Gemma4STC  # noqa: E402
from stc.config import CacheConfig, ModelConfig  # noqa: E402

base = kvbase.base
STC_VERSION = "gemma_stc_rekv_v1"
BACKEND = "gemma4_rekv_stc_hybrid_kv_transformers"
MEMORY_MODE = "gemma4_hybrid_kv_stc"

_STC: Optional[Gemma4STC] = None
_KV_PARSE_ARGS = kvbase.parse_args  # kept before main() replaces kvbase.parse_args


class Gemma4ReKVSTCMemory(kvbase.Gemma4ReKVKVMemory):
    """The ReKV KV memory with STC token compression for frames and audio."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if _STC is None:
            raise RuntimeError("STC was not enabled on the model")
        self.stc = _STC
        self.stc.reset()  # one STC stream per dialogue, as the Qwen runner resets per dialogue

    def _encode_audio_clipped(self, video_path: Path, timestamp: float, tag: str) -> Optional[torch.Tensor]:
        """Base audio window (cut at the question time); STC-Pruner instead of average pooling."""
        half = max(0.1, float(self.args.audio_window_sec) / 2.0)
        start = max(0.0, timestamp - half)
        end = timestamp + half if self.audio_limit is None else min(timestamp + half, self.audio_limit)
        if end - start < 0.1:
            return None
        audio_path = self._extract_audio_clip(video_path, start, end, tag)
        if audio_path is None:
            return None
        try:
            audio = self.adapter.encode_audio_file(audio_path, self.processor, self.model, str(base.model_device(self.model)))
        except Exception:
            self.audio_failures += 1
            return None
        if audio is None or audio.numel() == 0:
            return None
        budget = int(self.args.audio_tokens_per_block)
        tokens = audio.reshape(-1, audio.shape[-1]).to(base.model_device(self.model))
        if self.stc.audio_pruner is not None and budget > 0:
            tokens = self.stc.prune_audio(tokens, budget)
        return base.resize_token_span(tokens, budget)

    def add_video_audio_blocks(self, video_path: Path, frames: Sequence[Image.Image], timestamps: Sequence[float], tag: str) -> int:
        if not frames:
            return 0
        # The vision tower runs with the STC-Cacher patch; frames are chunks in stream order.
        visual_features = self.adapter.encode_frames(frames, self.processor, self.model, str(base.model_device(self.model)))
        budget = int(self.args.visual_block_tokens)
        device = base.model_device(self.model)
        visuals: List[torch.Tensor] = []
        audios: List[Optional[torch.Tensor]] = []
        for idx, (visual_raw, timestamp) in enumerate(zip(visual_features, timestamps)):
            tokens = visual_raw.reshape(-1, visual_raw.shape[-1]).to(device)
            visuals.append(base.resize_token_span(self.stc.prune_visual(tokens, budget), budget))
            audios.append(self._encode_audio_clipped(video_path, float(timestamp), f"{tag}_block{idx:04d}"))
        added = self.kv.add_blocks(visuals, audios, [float(t) for t in timestamps])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return added


def add_stc_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--stc-cacher-mode", choices=["auto", "gemma4_selective", "none"], default="auto")
    parser.add_argument("--stc-update-token-ratio", type=float, default=0.25)
    parser.add_argument("--stc-cache-interval", type=int, default=2)
    parser.add_argument("--stc-prune-strategy", choices=["gaussian", "dual_anchor"], default="gaussian")
    parser.add_argument("--stc-channel-keep-ratio", type=float, default=0.5)
    parser.add_argument("--stc-spatial-temporal-alpha", type=float, default=0.5)
    parser.add_argument("--stc-audio-pruner", choices=["on", "off"], default="on")


def parse_args() -> argparse.Namespace:
    """kvbase.parse_args (base options + replay options) plus the STC options."""
    parse = argparse.ArgumentParser.parse_args

    def add_and_parse(parser: argparse.ArgumentParser, args: Any = None, namespace: Any = None) -> argparse.Namespace:
        if not any(action.dest == "stc_cacher_mode" for action in parser._actions):
            add_stc_args(parser)
        return parse(parser, args, namespace)

    argparse.ArgumentParser.parse_args = add_and_parse
    try:
        return _KV_PARSE_ARGS()
    finally:
        argparse.ArgumentParser.parse_args = parse


def enable_stc(model: Any, args: argparse.Namespace) -> Gemma4STC:
    cache_config = CacheConfig(
        strategy="none" if args.stc_cacher_mode == "none" else "selective",
        update_token_ratio=float(args.stc_update_token_ratio),
        cache_interval=int(args.stc_cache_interval),
    )
    model_config = ModelConfig(
        token_per_frame=int(args.visual_block_tokens),
        prune_strategy=args.stc_prune_strategy,
        channel_keep_ratio=float(args.stc_channel_keep_ratio),
        spatial_temporal_alpha=float(args.stc_spatial_temporal_alpha),
    )
    return Gemma4STC(
        model,
        cache_config=cache_config,
        model_config=model_config,
        cacher_mode=args.stc_cacher_mode,
        audio_pruner=args.stc_audio_pruner == "on",
    )


def main() -> int:
    global _STC
    load_gemma = base.load_gemma

    def load_with_stc(args: argparse.Namespace):
        global _STC
        adapter, tokenizer, model, processor = load_gemma(args)
        _STC = enable_stc(model, args)
        return adapter, tokenizer, model, processor

    original_relabel = kvbase.relabel

    def relabel(result):
        result = original_relabel(result)
        result["memory_mode"] = MEMORY_MODE
        result["stc_version"] = STC_VERSION
        result["stc"] = _STC.describe() if _STC is not None else None
        for turn in result.get("turn_outputs", []):
            turn["memory_mode"] = MEMORY_MODE
        return result

    base.load_gemma = load_with_stc
    kvbase.relabel = relabel
    kvbase.parse_args = parse_args
    kvbase.Gemma4ReKVKVMemory = Gemma4ReKVSTCMemory  # kvbase.main installs this class as base.Gemma4ReKVMemory
    kvbase.BACKEND = BACKEND
    kvbase.MEMORY_MODE = MEMORY_MODE
    return kvbase.main()


if __name__ == "__main__":
    raise SystemExit(main())
