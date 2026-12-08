#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Segment-level multimodal video descriptions (V2).

The video is cut into short clips that follow the ASR speech segments (a
sliding window over the speech timeline, see ``create_video_segments``). For
every clip, 32 uniformly sampled frames are given to a vision-language model
(default: Qwen3.5-27B, which is natively multimodal) and a free-form
paragraph description is generated.

Two prompt variants are supported:

* default (audio-visual): frames and the transcribed speech of the clip are
  interleaved in time order and the model is asked to combine both;
* ``--visual-only``: speech is still used upstream to define the clip
  boundaries, but no speech text is put in the prompt and the model is asked
  to describe the visual content only. This is the variant used to build the
  visual-only benchmark split.
"""

import argparse
import gc
import json
import os
import time

# Segmentation parameters
MAX_SEGMENT_DURATION = 16  # maximum clip length in seconds
SLIDE_WINDOW = 8  # sliding-window stride in seconds
FRAMES_PER_SEGMENT = 32  # fixed number of frames per clip
TARGET_SIZE = (336, 336)  # frame resolution fed to the VLM


def parse_args():
    parser = argparse.ArgumentParser(description="Generate segment-level multimodal video descriptions with a VLM")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-27B",
                        help="Vision-language model (Hugging Face id or local path)")
    parser.add_argument("--video", type=str, required=True, help="Path to the video file")
    parser.add_argument("--transcript", type=str, required=True,
                        help="Whisper transcript JSON (<video_id>_transcription.json)")
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    parser.add_argument("--output-dir", type=str, default="work/construction/video_descriptions",
                        help="Output directory (used when --output is not given)")
    parser.add_argument("--visual-only", action="store_true",
                        help="Do not put speech text in the VLM prompt; describe visual content only")
    parser.add_argument("--debug", action="store_true",
                        help="Print model/processor types and input tensor info (for debugging device-side asserts)")
    return parser.parse_args()


def fill_speech_gaps(segments, vid_duration, gap_threshold=0.0):
    """Insert empty (no-speech) segments before the first speech segment,
    between speech segments and after the last one whenever the gap exceeds
    ``gap_threshold``, so that the whole video is covered."""
    if not segments:
        return [{'start': 0.0, 'end': vid_duration, 'text': ''}]

    filled_segments = []

    # Leading gap
    if segments[0]['start'] > gap_threshold:
        filled_segments.append({
            'start': 0.0,
            'end': segments[0]['start'],
            'text': ''
        })

    for i, seg in enumerate(segments):
        filled_segments.append(seg)

        # Gap to the next segment
        if i < len(segments) - 1:
            next_seg = segments[i + 1]
            gap = next_seg['start'] - seg['end']
            if gap > gap_threshold:
                filled_segments.append({
                    'start': seg['end'],
                    'end': next_seg['start'],
                    'text': ''  # empty string = no speech
                })

    # Trailing gap
    last_end = segments[-1]['end']
    if vid_duration - last_end > gap_threshold:
        filled_segments.append({
            'start': last_end,
            'end': vid_duration,
            'text': ''
        })

    return filled_segments


def create_video_segments(speech_segments, max_duration=16, slide_window=8):
    """
    Build video clips from the (gap-filled) speech segments with a sliding window.

    Strategy:
    1. Slide along the time axis by ``slide_window`` seconds.
    2. Each window collects all consecutive speech segments that fit within
       ``max_duration`` seconds.
    3. A single speech segment longer than ``max_duration`` forms its own clip.
    4. Consecutive clips overlap (overlap = max_duration - slide_window).
    """
    if not speech_segments:
        return []

    video_segments = []
    segment_id = 0

    video_start = speech_segments[0]['start']
    video_end = speech_segments[-1]['end']

    current_window_start = video_start
    last_search_idx = 0  # where the previous search started, to avoid rescanning

    start_create_time = time.time()
    last_print_time = start_create_time

    while current_window_start < video_end:
        # Progress report every 5 seconds
        current_time = time.time()
        if current_time - last_print_time >= 5:
            progress = (current_window_start - video_start) / (video_end - video_start) * 100
            print(f"  Building clips: {len(video_segments)} so far, at {current_window_start:.1f}s / {video_end:.1f}s ({progress:.1f}%)")
            last_print_time = current_time

        # Find the latest speech segment that starts at or before the window start
        segment_speeches = []
        actual_start = None
        actual_end = None
        start_speech_idx = None

        for idx in range(last_search_idx, len(speech_segments)):
            speech = speech_segments[idx]
            if speech['start'] <= current_window_start:
                start_speech_idx = idx
            else:
                break

        if start_speech_idx is not None:
            last_search_idx = max(0, start_speech_idx - 1)  # keep a small margin

        # Collect speech segments starting from there
        if start_speech_idx is not None:
            for idx in range(start_speech_idx, len(speech_segments)):
                speech = speech_segments[idx]
                speech_start = speech['start']
                speech_end = speech['end']
                speech_duration = speech_end - speech_start

                if actual_start is None:
                    # First speech segment of the window
                    segment_speeches.append(speech)
                    actual_start = speech_start
                    actual_end = speech_end
                    # A first segment longer than max_duration forms its own clip
                    if speech_duration > max_duration:
                        break
                else:
                    # Add the next segment only if the clip stays within max_duration
                    potential_duration = speech_end - actual_start
                    if potential_duration <= max_duration:
                        segment_speeches.append(speech)
                        actual_end = speech_end
                    else:
                        break

        if segment_speeches:
            long_speech_found = None
            for speech in segment_speeches:
                if (speech['end'] - speech['start']) > max_duration:
                    long_speech_found = speech
                    break

            if long_speech_found:
                # An over-long speech segment becomes a clip on its own
                segment_id += 1
                long_duration = long_speech_found['end'] - long_speech_found['start']
                video_segments.append({
                    'segment_id': segment_id,
                    'start_time': round(long_speech_found['start'], 2),
                    'end_time': round(long_speech_found['end'], 2),
                    'speeches': [long_speech_found],
                    'duration': round(long_duration, 2)
                })
                # The next window starts after this long segment
                current_window_start = long_speech_found['end']
            else:
                # Normal case: the clip ends at the end of its last speech segment
                segment_id += 1
                segment_start = actual_start
                segment_end = actual_end

                video_segments.append({
                    'segment_id': segment_id,
                    'start_time': round(segment_start, 2),
                    'end_time': round(segment_end, 2),
                    'speeches': segment_speeches,
                    'duration': round(segment_end - segment_start, 2)
                })

                # Next window position: if the first speech segment is longer
                # than the stride, continue from its end; otherwise slide by
                # ``slide_window`` but always move past actual_end (the 0.01 s
                # offset avoids an infinite loop from float rounding).
                first_speech = segment_speeches[0]
                first_speech_duration = first_speech['end'] - first_speech['start']

                if first_speech_duration > slide_window:
                    current_window_start = first_speech['end']
                else:
                    current_window_start = max(actual_start + slide_window, actual_end + 0.01)
        else:
            # No speech in this window: keep sliding
            current_window_start += slide_window

    return video_segments


def extract_frames_uniformly(video_path, start_time, end_time, num_frames, target_size=None):
    """
    Uniformly sample ``num_frames`` frames from [start_time, end_time).
    Frames are read sequentially instead of seeking, because seeking is
    unreliable for videos with broken timestamps.
    """
    import cv2
    import numpy as np
    from PIL import Image

    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)

    segment_duration = end_time - start_time
    if segment_duration <= 0:
        cap.release()
        return []

    start_frame = int(start_time * video_fps)
    end_frame = int(end_time * video_fps)

    if num_frames <= 1:
        frame_indices = [start_frame]
    else:
        frame_indices = np.linspace(start_frame, end_frame - 1, num_frames, dtype=int)

    frames_to_extract_set = set(frame_indices)

    # Skip all frames before start_frame
    current_frame_idx = 0
    while current_frame_idx < start_frame:
        ret = cap.grab()
        if not ret:
            cap.release()
            return []
        current_frame_idx += 1

    frames = []
    while current_frame_idx < end_frame:
        if current_frame_idx in frames_to_extract_set:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            if target_size:
                pil_image = pil_image.resize(target_size, Image.LANCZOS)
            frames.append(pil_image)
        else:
            ret = cap.grab()
            if not ret:
                break
        current_frame_idx += 1

    cap.release()
    return frames


def build_content(frames, speeches, start_time, end_time, visual_only=False):
    """Build the user-message content list for one clip."""
    content = []

    if visual_only:
        # Visual-only: speech is only used upstream for segmentation and is
        # not put in the VLM prompt.
        content.append({
            "type": "text",
            "text": f"[Video frames {start_time:.1f}s - {end_time:.1f}s]:"
        })
        for frame in frames:
            content.append({"type": "image", "image": frame})

        prompt = f"""You are analyzing a video segment from {start_time:.1f}s to {end_time:.1f}s.

The video frames covering this time range are provided above.

Please describe this video segment based on the visual content only. Provide a comprehensive description in a natural paragraph format."""
    else:
        # Audio-visual: interleave frames and speech in time order
        if not speeches:
            # No speech: the whole clip is a single frame group
            content.append({
                "type": "text",
                "text": f"[Video frames {start_time:.1f}s - {end_time:.1f}s]:"
            })
            for frame in frames:
                content.append({"type": "image", "image": frame})
        else:
            # Distribute the frames evenly over the speech segments
            num_speeches = len(speeches)
            frames_per_speech = len(frames) // num_speeches
            remaining_frames = len(frames) % num_speeches

            frame_idx = 0
            for i, speech in enumerate(speeches):
                speech_start = speech['start']
                speech_end = speech['end']
                speech_text = speech['text'].strip()

                num_frames = frames_per_speech
                if i < remaining_frames:
                    num_frames += 1

                content.append({
                    "type": "text",
                    "text": f"[Video frames {speech_start:.1f}s - {speech_end:.1f}s]:"
                })
                for _ in range(num_frames):
                    if frame_idx < len(frames):
                        content.append({
                            "type": "image",
                            "image": frames[frame_idx]
                        })
                        frame_idx += 1

                content.append({
                    "type": "text",
                    "text": f"[Speech {speech_start:.1f}s - {speech_end:.1f}s]: {speech_text}"
                })

        prompt = f"""You are analyzing a video segment from {start_time:.1f}s to {end_time:.1f}s.

The video frames and corresponding speech content (with timestamps) are provided above in an interleaved manner.

Please describe this video segment by combining both the visual content and the speech. Provide a comprehensive description in a natural paragraph format."""

    content.append({
        "type": "text",
        "text": prompt
    })
    return content


def generate_description(model, processor, frames, speeches, segment_idx, start_time, end_time,
                         visual_only=False, debug=False):
    """Generate the description of one clip with the VLM."""
    print(f"  Generating description (clip {segment_idx}, {start_time:.1f}s - {end_time:.1f}s)...")
    print(f"  Frames: {len(frames)}, speech segments: {len(speeches)}")

    content = build_content(frames, speeches, start_time, end_time, visual_only=visual_only)

    # Prepend /nothink as a text item to disable thinking mode (the processor
    # does not accept enable_thinking, and a system message cannot be a plain string).
    nothink_item = {"type": "text", "text": "/nothink\n"}
    messages = [
        {
            "role": "user",
            "content": [nothink_item] + content
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    inputs = inputs.to(model.device)

    if debug:
        vocab_size = getattr(
            getattr(model.config, "text_config", None) or model.config,
            "vocab_size",
            None,
        )
        print("[DEBUG] model:", type(model).__name__)
        print("[DEBUG] processor:", type(processor).__name__)
        print("[DEBUG] model.config:", type(model.config).__name__)
        if hasattr(model.config, "vision_start_token_id"):
            print("[DEBUG] vision_start_token_id:", model.config.vision_start_token_id)
        if hasattr(model.config, "vision_end_token_id"):
            print("[DEBUG] vision_end_token_id:", model.config.vision_end_token_id)
        if hasattr(model.config, "video_token_id"):
            print("[DEBUG] video_token_id:", model.config.video_token_id)
        print("[DEBUG] vocab_size:", vocab_size)
        for k, v in inputs.items():
            if hasattr(v, "shape"):
                print(f"[DEBUG] {k}: shape={v.shape}, dtype={v.dtype}, device={v.device}")
            else:
                print(f"[DEBUG] {k}: type={type(v).__name__}, value={v}")
        if "input_ids" in inputs:
            ids = inputs["input_ids"]
            print("[DEBUG] input_ids min:", ids.min().item(), "max:", ids.max().item())
            if vocab_size is not None and ids.max().item() >= vocab_size:
                print("[DEBUG] *** possible out-of-range id: input_ids.max() >= vocab_size ***")
        if "video_grid_thw" in inputs:
            print("[DEBUG] video_grid_thw:", inputs["video_grid_thw"])

    generated_ids = model.generate(**inputs, max_new_tokens=2048, do_sample=False)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    description = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    # Strip thinking content (the model may still emit <think>...</think>)
    if '</think>' in description:
        description = description[description.rfind('</think>') + len('</think>'):].strip()

    print("  ✓ Description generated")
    print()
    print("=" * 70)
    print(f"Description of clip {segment_idx}:")
    print("=" * 70)
    print(description)
    print("=" * 70)
    print()

    return description


def load_model(model_name, debug=False):
    """Load the VLM in strict-GPU mode (no CPU/disk offload)."""
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("Strict GPU mode: CUDA is not available; refusing to fall back to CPU/disk offload.")

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_name,
        dtype="auto",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_name)
    print("✓ Model loaded")
    if debug:
        print("[DEBUG] model and processor loaded from:", model_name)
        print("[DEBUG] model:", type(model).__name__, "| processor:", type(processor).__name__)
        print("[DEBUG] config.vision_start_token_id:", getattr(model.config, "vision_start_token_id", "N/A"))
        print("[DEBUG] config.vision_end_token_id:", getattr(model.config, "vision_end_token_id", "N/A"))
        print("[DEBUG] config.video_token_id:", getattr(model.config, "video_token_id", "N/A"))
        print("[DEBUG] vocab_size:", getattr(getattr(model.config, "text_config", None) or model.config, "vocab_size", "N/A"))
    print()

    print("Device placement:")
    print(f"  Visible GPUs: {torch.cuda.device_count()}")
    if hasattr(model, 'hf_device_map'):
        print("  Model modules per device:")
        device_distribution = {}
        for _, device in model.hf_device_map.items():
            device_distribution[device] = device_distribution.get(device, 0) + 1
        for device, count in sorted(device_distribution.items(), key=lambda x: str(x[0])):
            print(f"    {device}: {count} modules")
        bad_devices = sorted({
            str(device) for device in model.hf_device_map.values()
            if str(device) in {"cpu", "disk", "meta"}
        })
        if bad_devices:
            raise RuntimeError(
                f"Strict GPU mode: model modules were placed on non-GPU devices {bad_devices}; "
                "refusing to run with CPU/disk offload."
            )
    else:
        print(f"  Model device: {next(model.parameters()).device}")
        if next(model.parameters()).device.type != "cuda":
            raise RuntimeError("Strict GPU mode: the model is not on CUDA; refusing to run on CPU.")

    try:
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"  GPU {i} ({torch.cuda.get_device_name(i)}): {allocated:.2f}GB / {total:.2f}GB allocated")
    except Exception as e:
        print(f"  [Warning] Could not query GPU memory: {e}")
    print()
    return model, processor


def main():
    args = parse_args()
    import cv2

    model_name = args.model
    video_path = args.video
    os.makedirs(args.output_dir, exist_ok=True)

    if args.output is None:
        model_short_name = model_name.rstrip('/').split('/')[-1].replace('-', '_').lower()
        video_basename = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(args.output_dir, f"{video_basename}_{model_short_name}_v2_description.json")
    else:
        output_path = args.output

    print("=" * 70)
    print("Multimodal video description (V2)")
    print("=" * 70)
    print(f"Model: {model_name}")
    print(f"Video: {video_path}")
    print(f"Transcript: {args.transcript}")
    print(f"Output: {output_path}")
    print(f"Mode: {'visual-only' if args.visual_only else 'audio-visual'}")
    print(f"Max clip length: {MAX_SEGMENT_DURATION}s, stride: {SLIDE_WINDOW}s, "
          f"frames per clip: {FRAMES_PER_SEGMENT}, resolution: {TARGET_SIZE[0]}x{TARGET_SIZE[1]}")
    print()

    with open(args.transcript, 'r', encoding='utf-8') as f:
        transcription_data = json.load(f)
    speech_segments = transcription_data['segments']
    print(f"✓ Loaded {len(speech_segments)} speech segments")

    temp_cap = cv2.VideoCapture(video_path)
    video_fps = temp_cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(temp_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration = total_frames / video_fps
    temp_cap.release()
    print(f"✓ Video: {video_fps} FPS, {total_frames} frames, {video_duration:.2f}s")

    speech_segments = fill_speech_gaps(speech_segments, video_duration, gap_threshold=0.0)
    print(f"✓ {len(speech_segments)} segments after filling the gaps (incl. leading/trailing/no-speech segments)")
    print()

    print("=" * 70)
    print(f"Loading {model_name} ...")
    print("=" * 70)
    model, processor = load_model(model_name, debug=args.debug)

    video_segments = create_video_segments(speech_segments, MAX_SEGMENT_DURATION, SLIDE_WINDOW)
    print(f"✓ Created {len(video_segments)} clips")
    for seg in video_segments[:5]:
        print(f"  Clip {seg['segment_id']}: {seg['start_time']:.1f}s - {seg['end_time']:.1f}s "
              f"(duration {seg['duration']:.1f}s, {len(seg['speeches'])} speech segments)")
    print()

    total_start_time = time.time()
    results = []

    for segment in video_segments:
        segment_start_time = time.time()

        segment_id = segment['segment_id']
        start_time = segment['start_time']
        end_time = segment['end_time']
        speeches = segment['speeches']

        print(f"[Clip {segment_id}] {start_time:.1f}s - {end_time:.1f}s")
        print("-" * 70)

        frames = extract_frames_uniformly(video_path, start_time, end_time, FRAMES_PER_SEGMENT, TARGET_SIZE)
        if len(frames) == 0:
            print("  ⚠ Could not extract frames, skipping")
            continue

        description = generate_description(
            model, processor, frames, speeches, segment_id, start_time, end_time,
            visual_only=args.visual_only, debug=args.debug,
        )

        segment_elapsed_time = time.time() - segment_start_time
        results.append({
            "segment_id": segment_id,
            "start_time": start_time,
            "end_time": end_time,
            "duration": end_time - start_time,
            "num_frames": len(frames),
            "num_speeches": len(speeches),
            "speeches": [{"start": s['start'], "end": s['end'], "text": s['text']} for s in speeches],
            "description": description,
            "processing_time": segment_elapsed_time
        })
        print(f"Clip {segment_id} took {segment_elapsed_time:.2f} s")
        print()

    total_elapsed_time = time.time() - total_start_time

    # Save results (no global summary is generated here, to avoid OOM)
    output_data = {
        "video_path": video_path,
        "model_name": model_name,
        "video_duration": video_duration,
        "max_segment_duration": MAX_SEGMENT_DURATION,
        "slide_window": SLIDE_WINDOW,
        "frames_per_segment": FRAMES_PER_SEGMENT,
        "total_segments": len(results),
        "segments": results,
        "processing_stats": {
            "total_time": total_elapsed_time,
            "average_time_per_segment": total_elapsed_time / len(results) if len(results) > 0 else 0
        }
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print(f"✓ Processed {len(results)} clips")
    print(f"✓ Saved to: {output_path}")
    print(f"Total time: {total_elapsed_time:.2f} s ({total_elapsed_time/60:.2f} min)")
    if results:
        print(f"Average per clip: {total_elapsed_time / len(results):.2f} s")
    print("=" * 70)

    import torch
    del model
    del processor
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
