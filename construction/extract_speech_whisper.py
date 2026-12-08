#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Speech extraction with OpenAI Whisper (default model: ``turbo``).

Writes the standard ``whisper.transcribe()`` result for one video to
``<output-dir>/<video_id>_transcription.json`` (plus a human-readable
``<video_id>_transcription.txt``). The JSON has the keys
``{"text", "segments": [{"start", "end", "text", ...}], "language"}``.

The helper functions in this module are reused by ``run_asr.py`` (batch ASR
over a video map, loading the model only once).
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large", "turbo"]


def resolve_audio_source(video_path: str) -> str:
    """Return the file Whisper should transcribe for ``video_path``.

    AMI Meeting Corpus videos usually have no audio track; the audio is
    distributed separately as ``<corpus>/audio/<meeting>.wav`` next to
    ``<corpus>/videos/<meeting>_<camera>.avi``. For such files the matching
    wav is used when it exists. All other videos are transcribed directly
    (Whisper extracts the audio stream with ffmpeg).
    """
    if "AMI_Corpus" not in video_path:
        return video_path
    try:
        video_p = Path(video_path)
        base_name = video_p.stem.split("_")[0]  # e.g. EN2001a_Corner -> EN2001a
        potential_audio = video_p.parent.parent / "audio" / f"{base_name}.wav"
        if potential_audio.exists():
            print(f"Found separate AMI Corpus audio file: {potential_audio}")
            return str(potential_audio)
        print(f"Matching AMI audio file not found: {potential_audio}")
    except Exception as e:  # pragma: no cover - defensive
        print(f"Error while looking for a separate audio file: {e}")
    return video_path


def transcribe_video(model, video_path: str, language: str = "en", verbose: bool = True) -> dict:
    """Transcribe one video; returns an empty transcript for silent videos."""
    source = resolve_audio_source(video_path)
    try:
        return model.transcribe(
            source,
            language=language,
            verbose=verbose,
            task="transcribe",
        )
    except RuntimeError as e:
        # Videos without an audio stream
        error_msg = str(e)
        if "does not contain any stream" in error_msg or "Failed to load audio" in error_msg:
            print("Warning: could not extract audio from the video (probably silent). "
                  "Writing an empty transcript.")
            print(f"Details: {error_msg}")
            return {"text": "", "segments": [], "language": "unknown"}
        raise


def transcription_path(output_dir, video_id: str) -> Path:
    return Path(output_dir) / f"{video_id}_transcription.json"


def save_transcription(result: dict, output_dir, video_id: str, write_txt: bool = True) -> Path:
    """Save the Whisper result as JSON (and optionally as plain text)."""
    os.makedirs(output_dir, exist_ok=True)
    output_file = transcription_path(output_dir, video_id)
    # Write to a temp file first so an interrupted run never leaves a
    # truncated transcript that later steps would treat as complete.
    tmp_file = output_file.with_suffix(".json.tmp")
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    os.replace(tmp_file, output_file)

    if write_txt:
        text_output_file = Path(output_dir) / f"{video_id}_transcription.txt"
        with open(text_output_file, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write("Full transcript\n")
            f.write("=" * 70 + "\n\n")
            f.write(result["text"] + "\n\n")
            f.write("=" * 70 + "\n")
            f.write("Segmented transcript (with timestamps)\n")
            f.write("=" * 70 + "\n\n")
            for i, segment in enumerate(result["segments"], 1):
                f.write(f"[{i}] {segment['start']:.2f}s - {segment['end']:.2f}s: {segment['text']}\n")
    return output_file


def load_whisper_model(model_name: str = "turbo", device=None):
    import whisper  # heavy import, kept local

    return whisper.load_model(model_name, device=device)


def main():
    parser = argparse.ArgumentParser(description="Whisper speech extraction for a single video")
    parser.add_argument("--video", type=str, required=True, help="Path to the video file")
    parser.add_argument("--video-id", type=str, default=None,
                        help="Video id used in the output file name (default: video file stem)")
    parser.add_argument("--output-dir", type=str, default="work/asr", help="Output directory")
    parser.add_argument("--model", type=str, default="turbo", choices=WHISPER_MODELS,
                        help="Whisper model version")
    parser.add_argument("--language", type=str, default="en", help="Language code (e.g. en)")
    args = parser.parse_args()

    import torch

    video_path = args.video
    video_id = args.video_id or os.path.splitext(os.path.basename(video_path))[0]

    print("=" * 70)
    print("Whisper speech extraction")
    print("=" * 70)
    print(f"Video file: {video_path}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    print(f"Loading Whisper {args.model} model...")
    model = load_whisper_model(args.model)
    print(f"Model loaded on {model.device}")
    print()

    start_time = datetime.now()
    result = transcribe_video(model, video_path, language=args.language, verbose=True)
    duration = (datetime.now() - start_time).total_seconds()

    print()
    print("=" * 70)
    print(f"Transcription finished in {duration:.2f} s")
    print("=" * 70)
    for i, segment in enumerate(result["segments"], 1):
        print(f"[{i}] {segment['start']:.2f}s - {segment['end']:.2f}s: {segment['text']}")

    output_file = save_transcription(result, args.output_dir, video_id)
    print()
    print(f"Saved: {output_file}")
    print(f"Detected language: {result['language']}")
    print(f"Number of segments: {len(result['segments'])}")
    print(f"Number of characters: {len(result['text'])}")


if __name__ == "__main__":
    main()
