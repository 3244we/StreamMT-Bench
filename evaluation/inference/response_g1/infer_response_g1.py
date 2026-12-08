#!/usr/bin/env python3
"""Response-G1 on StreamMT-Bench, adapted from the official code.

Official code: https://github.com/PolyX-Research/Response-G1 (see evaluation/third_party/README.md)
(eval_streamingbench_reactive.py + response_graph/Scene_Graph.py). Its reactive
pipeline, kept here, is: at the question time, generate a query-guided scene
graph from the newest frame, store it in a graph bank, and answer from the
streamed frames (each prefixed by "<t seconds>") plus the newest graph.

Adaptations, all required by the benchmark protocol:
- frames: the official runner feeds every streamed frame; we feed frames sampled
  uniformly over the visible prefix, the last one at the question time, so the
  visual input fits the shared 4K budget (Qwen: 20 frames at 448x448 = 196 tokens
  each, the official resolution; Gemma4: 11 frames with native 6 s audio, as Uniform);
- speech: Qwen gets timestamp-aligned ASR (6 s window per frame, 384-token cap,
  as Uniform); Gemma4 gets native audio per frame;
- backbones: Qwen3.5/Qwen3.8 through the native processor, Gemma4 through
  merged multimodal embeddings (StreamChat Gemma4 adapter convention);
- open-ended multi-turn answers with the shared selective dialogue context and
  a 2,048-token answer cap, instead of a single multiple-choice letter.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = Path(os.environ.get("STREAMMT_PACKAGE_ROOT", SCRIPT_DIR.parents[2]))
# Unmodified upstream Response-G1 checkout (only response_graph/Scene_Graph.py is imported).
UPSTREAM_ROOT = Path(os.environ.get("RESPONSE_G1_ROOT", PACKAGE_ROOT / "evaluation" / "third_party" / "Response-G1"))
SUPPORT_DIR = Path(os.environ.get("STREAMMT_REKV_FAIR_DIR", SCRIPT_DIR.parent / "rekv_fair"))
REKV_KV_DIR = Path(os.environ.get("STREAMMT_REKV_KV_DIR", SCRIPT_DIR.parent / "rekv_kv"))
sys.path[:0] = [
    str(SCRIPT_DIR),
    str(UPSTREAM_ROOT),
    str(Path(os.environ.get("STREAMMT_REKV_ROOT", SCRIPT_DIR.parent / "rekv"))),
    str(Path(os.environ.get("STREAMMT_STREAMCHAT_ROOT", SCRIPT_DIR.parent / "streamchat"))),
    str(SUPPORT_DIR),
    str(REKV_KV_DIR),
]

import torch  # noqa: E402
from decord import VideoReader, cpu  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import LogitsProcessor, LogitsProcessorList  # noqa: E402
from transformers import logging as hf_logging  # noqa: E402

from multiturn_dialogue_inference.infer_multiturn_dialogues import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_PRECOMPUTED_ASR_DIR,
    avg_generation_time,
    build_run_dir,
    configure_cache,
    load_completed,
    load_json,
    load_precomputed_subtitle_segments,
    load_video_map,
    normalize_turns,
    resolve_video_path,
    row_id,
    safe_float,
    should_keep_row,
    write_json,
)
from response_graph.Scene_Graph import (  # noqa: E402  (official helpers, unchanged)
    format_scene_graphs_for_prompt_offline,
    parse_scene_graph_response,
)

BACKEND_NAME = "response_g1_streammt"

# Verbatim from Response-G1/response_graph/Scene_Graph.py::Scene_Graph_generation_po_frame.
SCENE_GRAPH_PROMPT = """
        As a scene graph analysis expert, please analyze the current video clip and generate a focused Scene Graph that is most relevant to the user's query.

        **User Query:** "{question}"

        **Analysis Guidelines:**
        - First, objectively describe what is actually present in the clip
        - Never invent objects or relationships that are not actually visible
        - Do NOT include duplicate triples with identical meaning

        **Scene Graph**
        - Format: [Subject, Relation, Object]
        - Include: Objects, their spatial relationships (near, left_of, right_of, above, below, etc), and actions (holding, walking, running, hitting, etc)

        Please only output the scene graph triplets in the following format:
        Scene Graph:
            1. [person, holding, cup]
            2. [dog, running_towards, park]
            3. [car, parked_near, building]
        ...
    """
SCENE_GRAPH_MAX_NEW_TOKENS = 256  # official generate_kwargs

# Official prompt_graph_context with the multiple-choice instruction replaced by
# an open-ended one; the official build_prompt drops the graph block when the bank is empty.
ANSWER_INSTRUCTION = (
    "You are an advanced video question-answering AI assistant. You have been provided with some frames "
    "from the video{speech} and a question related to the video. Your task is to carefully analyze the video "
    "and answer the question. Give the specific answer, not a broad scene description."
)


class FirstTokenTimer(LogitsProcessor):
    """Records when the first next-token distribution is ready (after prefill)."""

    def __init__(self, started: float) -> None:
        self.started = started
        self.first_token_sec: Optional[float] = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.first_token_sec is None:
            self.first_token_sec = time.time() - self.started
        return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Response-G1 (official reactive pipeline) on StreamMT-Bench.")
    parser.add_argument("--backend", choices=("qwen35_asr", "gemma4_native"), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, default=None)
    parser.add_argument("--video-map", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--precomputed-asr-dir", type=Path, default=DEFAULT_PRECOMPUTED_ASR_DIR)
    parser.add_argument("--answer-frames", type=int, default=None, help="Default: 20 (Qwen), 11 (Gemma4).")
    parser.add_argument("--frame-pixels", type=int, default=448 * 448, help="Qwen min=max pixels (official 448x448).")
    parser.add_argument("--speech-window-sec", type=float, default=6.0)
    parser.add_argument("--asr-max-tokens", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--dialogue-context-mode", choices=("none", "gt", "self"), default="self")
    parser.add_argument("--dialogue-context-manager", choices=("none", "selective"), default="selective")
    parser.add_argument("--dialogue-context-manager-max-new-tokens", type=int, default=512)
    parser.add_argument("--dialogue-context-manager-max-chars", type=int, default=1200)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--selection-mode", choices=("by_reward", "by_combined"), default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-missing-video", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    # The scheduler injects values as argparse defaults, which skips `choices`.
    if args.backend not in ("qwen35_asr", "gemma4_native"):
        raise ValueError(f"Unknown backend: {args.backend!r}")
    if args.answer_frames is None:
        args.answer_frames = 20 if args.backend == "qwen35_asr" else 11
    if args.temperature and args.temperature > 0:
        raise ValueError("Response-G1 decodes greedily (official do_sample=False).")
    return args


def frame_timestamps(target_time: float, duration: float, count: int, fps: float) -> List[float]:
    """Uniform over [0, target_time]; the last frame sits at the question time."""
    last = max(0.0, min(float(target_time), duration - 1.0 / max(fps, 1e-6)))
    if count <= 1 or last <= 0:
        return [last]
    return [last * i / (count - 1) for i in range(count)]


def read_frames(video_path: Path, timestamps: Sequence[float]) -> List[Image.Image]:
    vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
    fps = float(vr.get_avg_fps()) or 1.0
    last_index = len(vr) - 1
    indices = [min(last_index, max(0, int(round(t * fps)))) for t in timestamps]
    return [Image.fromarray(frame) for frame in vr.get_batch(indices).asnumpy()]


def aligned_transcript(
    segments: Sequence[Dict[str, Any]],
    timestamps: Sequence[float],
    target_time: float,
    window_sec: float,
    max_tokens: int,
    tokenizer: Any,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Uniform's per-frame fixed-window ASR, clipped to the visible prefix and a token cap."""
    half = window_sec / 2.0
    snippets: List[Dict[str, Any]] = []
    for ts in timestamps:
        lo, hi = max(0.0, ts - half), min(float(target_time), ts + half)
        texts = [s["text"] for s in segments if s["end"] > lo and s["start"] < hi and s["start"] <= target_time]
        if texts:
            snippets.append({"timestamp": ts, "start": lo, "end": hi, "text": " ".join(texts)})
    if not snippets:
        return "", []
    per_snippet = max(1, max_tokens // len(snippets))
    lines = []
    for snippet in snippets:
        ids = tokenizer(snippet["text"], add_special_tokens=False).input_ids
        if len(ids) > per_snippet:
            snippet["text"] = tokenizer.decode(ids[:per_snippet], skip_special_tokens=True).strip()
            snippet["truncated"] = True
        lines.append(f"[{snippet['start']:.1f}s-{snippet['end']:.1f}s] {snippet['text']}")
    return "Transcript near the provided frames:\n" + "\n".join(lines), snippets


def graph_block(bank: Sequence[Tuple[float, Dict[str, Any]]]) -> str:
    """Official build_prompt with get_newest_graph()."""
    if not bank:
        return ""
    timestamp, graph = bank[-1]
    text = format_scene_graphs_for_prompt_offline([graph])
    return f"The relative scene graph shows:\n<{timestamp:.1f} seconds>:{text}"


class QwenBackend:
    speech = " with its speech transcript"

    def __init__(self, args: argparse.Namespace) -> None:
        import infer_qwen35_direct_timed as q35

        self.q35 = q35
        self.args = args
        if args.model_path is None:
            args.model_path = q35.DEFAULT_QWEN35_MODEL
        self.processor, self.model = q35.load_qwen35(args)
        self.tokenizer = self.processor.tokenizer

    def prepare(self, video_path: Path, timestamps: Sequence[float]) -> List[Any]:
        return read_frames(video_path, timestamps)

    def frame_items(self, timestamp: float, frame: Any) -> List[Dict[str, Any]]:
        pixels = int(self.args.frame_pixels)
        return [
            {"type": "text", "text": f"<{timestamp:.1f} seconds>"},
            {"type": "image", "image": frame, "min_pixels": pixels, "max_pixels": pixels},
        ]

    @torch.inference_mode()
    def generate(self, items: List[Dict[str, Any]], max_new_tokens: int) -> Tuple[str, Dict[str, Any]]:
        from qwen_vl_utils import process_vision_info

        started = time.time()
        messages = [{"role": "user", "content": items}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        patch_size = int(getattr(self.processor.image_processor, "patch_size", 14) or 14)
        vision = process_vision_info(messages, image_patch_size=patch_size)
        images, videos = vision[0], vision[1]
        inputs = self.processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt")
        inputs = inputs.to(self.q35.model_device(self.model))
        timer = FirstTokenTimer(started)
        generated = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            logits_processor=LogitsProcessorList([timer]),
        )
        prompt_len = int(inputs["input_ids"].shape[1])
        new_ids = generated[0, prompt_len:]
        answer = self.processor.decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        if "</think>" in answer:
            answer = answer.split("</think>", 1)[1].strip()
        image_token_id = getattr(self.model.config, "image_token_id", None)
        visual_tokens = int((inputs["input_ids"][0] == image_token_id).sum()) if image_token_id is not None else None
        return answer, {
            "first_token_sec": timer.first_token_sec,
            "full_generate_sec": time.time() - started,
            "input_total_context_tokens": prompt_len,
            "input_visual_tokens": visual_tokens,
            "num_generated_tokens": int(new_ids.shape[0]),
        }

    def manage_context(self, raw_history_text: str, question: str) -> Tuple[str, Dict[str, Any]]:
        return self.q35.manage_dialogue_context(
            processor=self.processor,
            model=self.model,
            raw_history_text=raw_history_text,
            question=question,
            max_new_tokens=int(self.args.dialogue_context_manager_max_new_tokens),
            max_chars=int(self.args.dialogue_context_manager_max_chars),
        )

    def format_history(self, history: Sequence[Dict[str, str]]) -> str:
        return self.q35.format_dialogue_history(history)


class GemmaBackend:
    speech = " with its audio"

    def __init__(self, args: argparse.Namespace) -> None:
        import infer_gemma4_rekv as g4
        import rekv_common

        self.g4 = g4
        self.args = args
        if args.model_path is None:
            args.model_path = g4.DEFAULT_GEMMA4_MODEL
        self.adapter, _, self.model, self.processor = g4.load_gemma(args)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.prefix, self.suffix = rekv_common.chat_template_split(self.tokenizer, system_text=None)
        cfg = self.model.config
        self.ids = {
            "image": int(cfg.image_token_id),
            "audio": int(cfg.audio_token_id),
            "boi": int(cfg.boi_token_id),
            "eoi": int(cfg.eoi_token_id),
            "boa": int(cfg.boa_token_id),
            "eoa": int(cfg.eoa_token_index),
        }
        self.device = g4.model_device(self.model)
        self.audio_failures = 0

    def _audio(self, video_path: Path, timestamp: float, tag: str, clipper: Any, limit: float) -> Optional[torch.Tensor]:
        """6 s window around the frame, never past the question time."""
        half = float(self.args.speech_window_sec) / 2.0
        start, end = max(0.0, timestamp - half), min(timestamp + half, float(limit))
        if end - start < 0.1:
            return None
        path = clipper._extract_audio_clip(video_path, start, end, tag)
        if path is None:
            return None
        try:
            audio = self.adapter.encode_audio_file(path, self.processor, self.model, str(self.device))
        except Exception:
            self.audio_failures += 1
            return None
        if audio is None or audio.numel() == 0:
            return None
        return audio.reshape(-1, audio.shape[-1]).cpu()

    def prepare(
        self, video_path: Path, timestamps: Sequence[float], clipper: Any = None, tag: str = "", limit: float = float("inf")
    ) -> List[Any]:
        frames = read_frames(video_path, timestamps)
        visuals = self.adapter.encode_frames(frames, self.processor, self.model, str(self.device))
        out = []
        for idx, (visual, timestamp) in enumerate(zip(visuals, timestamps)):
            audio = self._audio(video_path, timestamp, f"{tag}_f{idx:03d}", clipper, limit) if clipper is not None else None
            out.append({"visual": visual.reshape(-1, visual.shape[-1]).cpu(), "audio": audio})
        return out

    def frame_items(self, timestamp: float, frame: Dict[str, Any]) -> List[Dict[str, Any]]:
        items = [{"type": "text", "text": f"<{timestamp:.1f} seconds>"}, {"type": "image", "embeds": frame["visual"]}]
        if frame.get("audio") is not None:
            items.append({"type": "audio", "embeds": frame["audio"]})
        return items

    @torch.inference_mode()
    def generate(self, items: List[Dict[str, Any]], max_new_tokens: int) -> Tuple[str, Dict[str, Any]]:
        started = time.time()
        ids: List[int] = list(self.tokenizer(self.prefix, add_special_tokens=False).input_ids)
        soft: List[bool] = [False] * len(ids)
        chunks: List[torch.Tensor] = []
        visual_tokens = audio_tokens = 0
        for item in items:
            if item["type"] == "text":
                text_ids = self.tokenizer(item["text"], add_special_tokens=False).input_ids
                ids.extend(text_ids)
                soft.extend([False] * len(text_ids))
                continue
            embeds = item["embeds"]
            kind = item["type"]
            open_id, close_id, slot_id = (
                (self.ids["boi"], self.ids["eoi"], self.ids["image"])
                if kind == "image"
                else (self.ids["boa"], self.ids["eoa"], self.ids["audio"])
            )
            n = int(embeds.shape[0])
            ids.extend([open_id] + [slot_id] * n + [close_id])
            soft.extend([False] + [True] * n + [False])
            chunks.append(embeds)
            if kind == "image":
                visual_tokens += n
            else:
                audio_tokens += n
        suffix_ids = self.tokenizer(self.suffix, add_special_tokens=False).input_ids
        ids.extend(suffix_ids)
        soft.extend([False] * len(suffix_ids))

        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        soft_mask = torch.tensor([soft], dtype=torch.bool, device=self.device)
        pad_id = getattr(self.tokenizer, "pad_token_id", None) or 0
        embed_ids = torch.where(soft_mask, torch.full_like(input_ids, int(pad_id)), input_ids)
        inputs_embeds = self.model.get_input_embeddings()(embed_ids)
        if chunks:
            soft_values = torch.cat(chunks, dim=0).to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            if int(soft_mask.sum()) != int(soft_values.shape[0]):
                raise RuntimeError("Gemma4 soft-token count does not match multimodal embeddings.")
            inputs_embeds[soft_mask] = soft_values
        generate_inputs: Dict[str, Any] = {
            "input_ids": input_ids,
            "inputs_embeds": inputs_embeds,
            "attention_mask": torch.ones_like(input_ids),
        }
        if hasattr(self.processor, "create_mm_token_type_ids"):
            rows = self.processor.create_mm_token_type_ids(input_ids.detach().cpu().tolist())
            generate_inputs["mm_token_type_ids"] = torch.tensor(rows, dtype=torch.long, device=self.device)
        timer = FirstTokenTimer(started)
        output = self.model.generate(
            **generate_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            logits_processor=LogitsProcessorList([timer]),
        )
        prompt_len = int(input_ids.shape[1])
        new_ids = output[0, prompt_len:] if output.shape[-1] > prompt_len else output[0]
        raw = self.processor.decode(new_ids, skip_special_tokens=False)
        answer = self.adapter._parse_response(self.processor, raw)
        return answer, {
            "first_token_sec": timer.first_token_sec,
            "full_generate_sec": time.time() - started,
            "input_total_context_tokens": prompt_len,
            "input_visual_tokens": visual_tokens,
            "input_audio_tokens": audio_tokens,
            "num_generated_tokens": int(new_ids.shape[0]),
        }

    def manage_context(self, raw_history_text: str, question: str) -> Tuple[str, Dict[str, Any]]:
        return self.g4.manage_dialogue_context(
            adapter=self.adapter,
            processor=self.processor,
            model=self.model,
            raw_history_text=raw_history_text,
            question=question,
            max_new_tokens=int(self.args.dialogue_context_manager_max_new_tokens),
            max_chars=int(self.args.dialogue_context_manager_max_chars),
        )

    def format_history(self, history: Sequence[Dict[str, str]]) -> str:
        return self.g4.format_dialogue_history(history)


def video_duration(video_path: Path, fallback: Optional[float]) -> Tuple[float, float]:
    vr = VideoReader(str(video_path), ctx=cpu(0), num_threads=1)
    fps = float(vr.get_avg_fps()) or 1.0
    duration = float(len(vr)) / fps
    if fallback and fallback > 0:
        duration = min(duration, float(fallback)) if duration > 0 else float(fallback)
    return duration, fps


def run_dialogue(backend: Any, video_path: Path, turns: Sequence[Any], row: Dict[str, Any], args: argparse.Namespace, run_dir: Path, row_key: str) -> Dict[str, Any]:
    duration, fps = video_duration(video_path, safe_float(row.get("video_duration") or row.get("duration")))
    is_gemma = isinstance(backend, GemmaBackend)
    clipper = None
    asr_segments: List[Dict[str, Any]] = []
    if is_gemma:
        clipper = backend.g4.Gemma4ReKVMemory(
            adapter=backend.adapter,
            processor=backend.processor,
            model=backend.model,
            args=argparse.Namespace(audio_window_sec=args.speech_window_sec),
            audio_cache_dir=run_dir / "audio_cache" / row_key,
        )
    else:
        asr_segments = load_precomputed_subtitle_segments(video_path, args.precomputed_asr_dir)

    graph_bank: List[Tuple[float, Dict[str, Any]]] = []
    history: List[Dict[str, str]] = []
    outputs: List[Dict[str, Any]] = []
    total_generation_sec = 0.0
    stream_time = 0.0
    for idx, turn in enumerate(turns, start=1):
        wall_started = time.time()
        target_time = turn.timestamp if turn.timestamp is not None else duration
        target_time = min(max(float(target_time), 0.0), duration)
        stream_interval_sec = max(0.0, target_time - stream_time)
        stream_time = max(stream_time, target_time)

        # Answer frames are sampled uniformly over [0, question time], so they can only be
        # prepared once the question has arrived (question-time work, as for Uniform).
        processing_started = time.time()
        timestamps = frame_timestamps(target_time, duration, int(args.answer_frames), fps)
        if is_gemma:
            frames = backend.prepare(video_path, timestamps, clipper=clipper, tag=f"t{idx}", limit=target_time)
        else:
            frames = backend.prepare(video_path, timestamps)
        video_processing_sec = time.time() - processing_started

        # Official reactive step: query-guided scene graph from the newest frame.
        graph_started = time.time()
        newest = frames[-1] if not is_gemma else {"visual": frames[-1]["visual"], "audio": None}
        graph_items = backend.frame_items(timestamps[-1], newest) + [
            {"type": "text", "text": SCENE_GRAPH_PROMPT.format(question=turn.question)}
        ]
        graph_raw, graph_timing = backend.generate(graph_items, SCENE_GRAPH_MAX_NEW_TOKENS)
        scene_graph = parse_scene_graph_response(graph_raw)
        if scene_graph.get("scene_graph"):
            graph_bank.append((timestamps[-1], scene_graph))
        graph_generation_sec = time.time() - graph_started

        # Shared dialogue-context protocol.
        active_history = list(history) if args.dialogue_context_mode in {"gt", "self"} else []
        raw_history_text = backend.format_history(active_history)
        history_text = raw_history_text
        context_debug: Optional[Dict[str, Any]] = None
        context_management_sec = 0.0
        if args.dialogue_context_mode in {"gt", "self"} and args.dialogue_context_manager == "selective" and active_history:
            context_started = time.time()
            history_text, context_debug = backend.manage_context(raw_history_text, turn.question)
            context_management_sec = time.time() - context_started
        elif args.dialogue_context_manager == "selective":
            context_debug = {"enabled": True, "skipped": "inactive_mode_or_empty_history", "raw_history_chars": len(raw_history_text), "managed_context_chars": 0}

        transcript_text, transcript_snippets = ("", [])
        if not is_gemma:
            transcript_text, transcript_snippets = aligned_transcript(
                asr_segments, timestamps, target_time, float(args.speech_window_sec), int(args.asr_max_tokens), backend.tokenizer
            )
        prompt_parts = [ANSWER_INSTRUCTION.format(speech=backend.speech)]
        graph_text = graph_block(graph_bank)
        if graph_text:
            prompt_parts.append(graph_text)
        if transcript_text:
            prompt_parts.append(transcript_text)
        if history_text:
            prompt_parts.append(history_text.strip())
        prompt_parts.append(f"Question: {turn.question}")
        answer_items: List[Dict[str, Any]] = []
        for timestamp, frame in zip(timestamps, frames):
            answer_items.extend(backend.frame_items(timestamp, frame))
        answer_items.append({"type": "text", "text": "\n\n".join(prompt_parts)})

        # Audit the shared memory payload separately from question/instructions
        # and the selective context (the benchmark gives the latter extra budget).
        payload_text = graph_text + ("\n\n" if graph_text and transcript_text else "") + transcript_text
        payload_text_tokens = len(backend.tokenizer(payload_text, add_special_tokens=False).input_ids)
        timestamp_tokens = sum(len(backend.tokenizer(f"<{ts:.1f} seconds>", add_special_tokens=False).input_ids) for ts in timestamps)
        boundary_tokens = 2 * len(timestamps)
        if is_gemma:
            boundary_tokens += 2 * sum(frame.get("audio") is not None for frame in frames)

        answer_started = time.time()
        pred_answer, answer_timing = backend.generate(answer_items, int(args.max_new_tokens))
        answer_generation_sec = time.time() - answer_started
        generation_sec = graph_generation_sec + answer_generation_sec
        total_generation_sec += generation_sec

        if args.dialogue_context_mode in {"gt", "self"}:
            context_answer = turn.answer if args.dialogue_context_mode == "gt" else pred_answer
            history.append({"role": "user", "content": turn.question})
            history.append({"role": "assistant", "content": str(context_answer or "")})

        # Timing: frame preparation and scene-graph generation both happen after the question,
        # before the answer; there is no background work during playback.
        inference_response_sec = context_management_sec + generation_sec
        stream_residual_precompute_sec = 0.0
        background_wait_sec = 0.0
        first_token_sec = answer_timing.get("first_token_sec")
        full_generate_sec = answer_timing.get("full_generate_sec")
        inference_before_answer_sec = max(0.0, inference_response_sec - context_management_sec - float(full_generate_sec or 0.0))
        online_rpd = serial_rpd = None
        if isinstance(first_token_sec, (int, float)):
            online_rpd = context_management_sec + video_processing_sec + inference_before_answer_sec + float(first_token_sec)
            serial_rpd = online_rpd
        online_response_sec = inference_response_sec + video_processing_sec
        outputs.append(
            {
                "turn": turn.turn_id or idx,
                "question": turn.question,
                "answer": turn.answer,
                "reference_answer": turn.answer,
                "pred_answer": str(pred_answer or "").replace("\n", " "),
                "prediction": str(pred_answer or "").replace("\n", " "),
                "timestamp": turn.timestamp,
                "target_time": float(target_time),
                "memory_mode": "response_g1_scene_graph",
                "dialogue_context_mode": args.dialogue_context_mode,
                "dialogue_context_manager": args.dialogue_context_manager,
                "dialogue_history_turns": len(active_history) // 2,
                "dialogue_context_raw_chars": len(raw_history_text),
                "dialogue_context_managed_chars": len(history_text),
                "dialogue_context_manager_debug": context_debug,
                "response_g1": {
                    "budget_memory_tokens": (answer_timing.get("input_visual_tokens") or 0) + (answer_timing.get("input_audio_tokens") or 0) + payload_text_tokens + timestamp_tokens + boundary_tokens,
                    "budget_text_tokens": payload_text_tokens,
                    "budget_timestamp_tokens": timestamp_tokens,
                    "budget_boundary_tokens": boundary_tokens,
                    "budget_target": 4096,
                    "budget_policy": "frames/AV-block count; graph+ASR+media share4096; selective context extra; no prompt truncation",
                    "answer_frame_timestamps": [round(t, 3) for t in timestamps],
                    "scene_graph_frame_timestamp": round(timestamps[-1], 3),
                    "scene_graph_raw": graph_raw,
                    "scene_graph_triplets": scene_graph.get("scene_graph", []),
                    "scene_graph_bank_size": len(graph_bank),
                    "graph_used_timestamp": graph_bank[-1][0] if graph_bank else None,
                    "graph_prompt_text": graph_text,
                    "graph_generation_timing": graph_timing,
                    "transcript_snippets": transcript_snippets,
                    "audio_failures": getattr(backend, "audio_failures", 0),
                },
                "implementation_version": BACKEND_NAME,
                "generation_sec": generation_sec,
                "scene_graph_generation_sec": graph_generation_sec,
                "answer_generation_sec": answer_generation_sec,
                "answer_first_token_sec": round(float(first_token_sec), 3) if isinstance(first_token_sec, (int, float)) else None,
                "answer_full_generate_sec": round(float(full_generate_sec), 3) if isinstance(full_generate_sec, (int, float)) else None,
                "answer_input_total_context_tokens": answer_timing.get("input_total_context_tokens"),
                "answer_input_memory_tokens": (answer_timing.get("input_visual_tokens") or 0) + (answer_timing.get("input_audio_tokens") or 0),
                "answer_generation_timing": answer_timing,
                "context_management_sec": context_management_sec,
                "inference_response_sec": inference_response_sec,
                "video_processing_sec": video_processing_sec,
                "memory_update_sec": 0.0,
                "pre_question_compute_sec": 0.0,
                "evidence_prepared_after_question": True,
                "question_time_video_processing_sec": round(video_processing_sec, 3),
                "stream_interval_sec": stream_interval_sec,
                "stream_hidden_precompute_sec": 0.0,
                "stream_residual_precompute_sec": stream_residual_precompute_sec,
                "stream_residual_parallel_memory_update_sec": round(stream_residual_precompute_sec, 3),
                "online_rpd_background_wait_sec": round(background_wait_sec, 3),
                "inference_before_answer_sec": round(inference_before_answer_sec, 3),
                "online_rpd_first_token_sec": round(online_rpd, 3) if online_rpd is not None else None,
                "serial_first_token_rpd_sec": round(serial_rpd, 3) if serial_rpd is not None else None,
                "online_response_parallel_sec": round(background_wait_sec + max(0.0, inference_response_sec - context_management_sec), 3),
                "online_response_sec": online_response_sec,
                "elapsed_sec": time.time() - wall_started,
                "raw_turn": turn.raw,
            }
        )
    return {
        "implementation_version": BACKEND_NAME,
        "video_path": str(video_path),
        "video_duration": duration,
        "backend": args.backend,
        "answer_frames": int(args.answer_frames),
        "memory_mode": "response_g1_scene_graph",
        "turn_outputs": outputs,
        "turns": outputs,
        "dialogue_context_mode": args.dialogue_context_mode,
        "dialogue_context_manager": args.dialogue_context_manager,
        "total_generation_sec": total_generation_sec,
        "avg_generation_sec_per_turn": total_generation_sec / len(outputs) if outputs else 0.0,
    }


def main() -> int:
    args = parse_args()
    configure_cache(args.cache_dir)
    hf_logging.set_verbosity_error()
    run_dir = build_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_jsonl = run_dir / "predictions.jsonl"
    write_json(
        run_dir / "run_config.json",
        {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "backend_impl": BACKEND_NAME, "upstream_root": str(UPSTREAM_ROOT)},
    )
    rows = load_json(args.dataset)
    video_map = load_video_map(args.video_map)
    completed = load_completed(predictions_jsonl) if args.resume else set()
    backend = None
    if not args.dry_run:
        backend = QwenBackend(args) if args.backend == "qwen35_asr" else GemmaBackend(args)

    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    started = time.time()
    iterable = rows[: args.limit] if args.limit is not None else rows
    for index, row in enumerate(tqdm(iterable, desc="response-g1")):
        if not should_keep_row(row, args.selection_mode):
            continue
        rid = row_id(row, index)
        if rid in completed:
            continue
        turns = normalize_turns(row)
        video_path = resolve_video_path(row, args.dataset, args.video_root, video_map)
        if not turns:
            skipped.append({"id": rid, "video_id": row.get("video_id"), "reason": "no_turns"})
            continue
        if video_path is None or not video_path.exists():
            skipped.append({"id": rid, "video_id": row.get("video_id"), "reason": "missing_video", "num_turns": len(turns)})
            continue
        record = {"id": rid, "dataset_id": rid, "video_id": row.get("video_id"), "num_turns": len(turns), "selection_modes": row.get("selection_modes")}
        if args.dry_run:
            result = record | {"video_path": str(video_path), "turns": [turn.__dict__ for turn in turns], "dry_run": True}
        else:
            try:
                result = record | run_dialogue(backend, video_path, turns, row, args, run_dir, rid)
            except Exception as exc:
                if args.debug:
                    traceback.print_exc()
                skipped.append({"id": rid, "video_id": row.get("video_id"), "reason": type(exc).__name__, "error": str(exc)})
                continue
        results.append(result)
        with predictions_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")

    write_json(run_dir / "predictions.json", results)
    write_json(run_dir / "skipped.json", skipped)
    summary = {
        "run_dir": str(run_dir),
        "dataset": str(args.dataset),
        "backend": args.backend,
        "backend_impl": BACKEND_NAME,
        "model": "dry-run" if args.dry_run else str(args.model_path),
        "processed": len(results),
        "skipped": len(skipped),
        "elapsed_sec": time.time() - started,
        "avg_generation_sec_per_turn": avg_generation_time(results),
        "created_at": datetime.now().isoformat(),
    }
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
