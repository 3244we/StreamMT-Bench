#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Iterative video event analysis:
feed the complete timeline each turn, generate exactly one event, replace the covered
segments with the confirmed event, and continue until the full video is segmented.

Per-event ``summary`` / ``detailed_description`` are composed deterministically
from the covered segment descriptions (see ``generate_detail_for_event``); the
LLM is used for event boundaries and for the inter-event clues.

``--visual-only`` mirrors the copy used to build the visual-only benchmark
split: the only difference is the wording of ``build_event_detail_prompt``
(no mention of speech). That prompt is not called by the current pipeline, so
the flag does not change the event-analysis output; it is accepted so that the
variant is fully reproducible from one code path.
"""

import json
import sys
import argparse
import os
from pathlib import Path

import time
import copy

MAX_MODEL_LENGTH = 40960  # hard cap on the model context length used for prompt budgeting
SAFETY_MARGIN = 256


def load_video_descriptions(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "descriptions" in data:
        raw_segments = data["descriptions"]
    elif "segments" in data:
        raw_segments = data["segments"]
    else:
        raise KeyError("Input JSON is missing the 'descriptions' or 'segments' field")

    descriptions = []
    for idx, seg in enumerate(raw_segments, start=1):
        segment_id = seg.get("segment_id", idx)
        start_time = seg.get("start_time")
        end_time = seg.get("end_time")
        description_text = seg.get("description")
        if start_time is None or end_time is None:
            raise ValueError(f"Segment {segment_id} is missing start_time/end_time")
        if description_text is None:
            description_text = ""
        descriptions.append({
            "segment_id": segment_id,
            "start_time": start_time,
            "end_time": end_time,
            "description": description_text,
        })
    data["_normalized_descriptions"] = descriptions
    return data


def build_timeline_entries(descriptions):
    entries = []
    for seg in descriptions:
        entries.append({
            "type": "segment",
            "segment_id": seg["segment_id"],
            "start": seg["start_time"],
            "end": seg["end_time"],
            "description": seg["description"],
        })
    entries.sort(key=lambda e: e["start"])
    return entries


def build_iteration_prompt(entries, events, tokenizer, max_new_tokens, feedback=None):
    pending_segments = [e for e in entries if e["type"] == "segment"]
    if not pending_segments:
        return None, None, None

    next_segment = pending_segments[0]
    if events:
        required_start = max(next_segment["start"], events[-1]["end"])
    else:
        required_start = next_segment["start"]

    # Fixed maximum-length budget
    allowed_input_tokens = MAX_MODEL_LENGTH - max_new_tokens - SAFETY_MARGIN
    
    # Build the fixed part of the prompt (without the timeline)
    if events:
        context_lines = []
        for evt in events[-3:]:
            summary = evt.get("summary", "")
            context_lines.append(
                f"  - Event {evt['event_id']}: \"{evt['title']}\" "
                f"({evt['start']:.1f}s - {evt['end']:.1f}s)\n"
                f"    Summary: {summary}"
            )
        context = "# Confirmed Events (most recent first)\n" + "\n".join(context_lines)
    else:
        context = "# Confirmed Events\nNone (this is the first event)."

    continuation_hint = ""
    if events:
        last_event = events[-1]
        continuation_hint = (
            f"\n# Continuation Guidance\n"
            f"The last confirmed event (Event {last_event['event_id']}) ends at {last_event['end']:.1f}s. "
            f"It covers: {last_event.get('summary', '')}\n"
            "Only start a new event when you detect a major transition in topic, speaker, visual layout, or narrative goal. "
            "If the current segments continue the same chapter-level theme, extend the previous event by including more segments before closing it.\n"
        )

    feedback_block = ""
    if feedback:
        feedback_block = f"\n# Feedback\nPlease fix the following issue from the previous attempt: {feedback}\n"

    # Fixed prompt template (the timeline is filled in below)
    prompt_template = """You are an expert video analyst. In each iteration you must produce exactly ONE new macro-level event.

{context}
{continuation_hint}
{feedback_block}# Granularity Guidelines
- Macro events typically span multiple consecutive segments that share the same narrator, scene, or narrative objective.
- Submitting an event that covers only one segment is strongly discouraged. Do this only when you can cite clear evidence that the very next segment launches a new chapter (different commentator, venue, storyline, or goal).
- When unsure, extend the event to include the next segment and justify the final boundary by contrasting the last included segment with the first excluded segment.

# Look-Ahead Reminder
Before proposing the boundary, examine at least the next two segments after segment {next_segment_id}. Your reasoning must reference the immediate next segment by id and explain why it cannot belong to the same event.

# Timeline (chronological)
Each entry is either a confirmed EVENT or a remaining SEGMENT. Review them in order to understand the narrative flow.

{timeline_text}

# Decision Checklist
1. Focus on the earliest uncovered segment (segment id {next_segment_id}).
2. If it continues the narrative of the most recent confirmed event, keep extending until you observe a decisive transition.
3. Identify the first major shift in speaker, visuals, objective, or storyline and stop the event at that boundary.
4. The event must start exactly at {required_start:.1f}s (this is fixed by the system) and end at the end time of one of the remaining segments.
5. Keep events coarse-grained unless a sharp change forces an earlier split; avoid micro events.
6. Ensure the coverage from {required_start:.1f}s to the chosen end_time has no gaps or overlaps.
7. If the event would still cover only one segment, provide explicit reasoning referencing the next segment’s id and content; otherwise the system will reject the attempt.

# Output Requirements
Return ONLY JSON with this structure:

{{{{
  \"event\": {{{{
    \"title\": \"Descriptive title\",
    \"end_time\": <float seconds>
  }}}},
  \"reasoning\": \"Explain why these segments belong together and why the selected end_time is the correct stopping point\"
}}}}

Notes:
- Do not mention the start time in the JSON; it is implicitly {required_start:.1f}s.
- Select an end_time that exactly matches the end boundary of the final segment you include.
- Provide concise but concrete reasoning referencing the observed transition signals.
- Output nothing outside the JSON.
"""

    # Build the timeline dynamically: first all confirmed events, then segments one by one until the budget is exceeded
    timeline_lines = []
    
    # Step 1: add all confirmed events
    for entry in entries:
        if entry["type"] == "event":
            summary = entry.get("summary", "")
            line = (
                f"[EVENT {entry['event_id']}] [{entry['start']:.1f}s - {entry['end']:.1f}s] "
                f"{entry['title']}\n  Summary: {summary}"
            )
            timeline_lines.append(line)
    
    # Step 2: add segments one by one, checking the token budget each time
    segments_added = 0
    total_segments = len([e for e in entries if e["type"] == "segment"])
    
    for entry in entries:
        if entry["type"] == "segment" or entry["type"] == "skipped":
            description = entry.get("description", "")
            if entry["type"] == "segment":
                line = (
                    f"[SEG {entry['segment_id']}] [{entry['start']:.1f}s - {entry['end']:.1f}s] "
                    f"{description}"
                )
            else:
                line = (
                    f"[SKIPPED SEG {entry['segment_id']}] [{entry['start']:.1f}s - {entry['end']:.1f}s] "
                    f"{description}"
                )
            
            # Render the full prompt with this segment added
            test_timeline = "\n".join(timeline_lines + [line])
            test_prompt = prompt_template.format(
                context=context,
                continuation_hint=continuation_hint,
                feedback_block=feedback_block,
                timeline_text=test_timeline,
                next_segment_id=next_segment['segment_id'],
                required_start=required_start
            )
            
            token_count = len(tokenizer(test_prompt, add_special_tokens=False)["input_ids"])
            
            if token_count > allowed_input_tokens:
                # Budget exceeded: stop adding
                remaining = total_segments - segments_added
                timeline_lines.append(f"... ({remaining} remaining segments not shown due to length limit)")
                break
            
            timeline_lines.append(line)
            segments_added += 1
    
    # Build the final prompt
    timeline_text = "\n".join(timeline_lines)
    final_prompt = prompt_template.format(
        context=context,
        continuation_hint=continuation_hint,
        feedback_block=feedback_block,
        timeline_text=timeline_text,
        next_segment_id=next_segment['segment_id'],
        required_start=required_start
    )
    
    # Final check
    final_token_count = len(tokenizer(final_prompt, add_special_tokens=False)["input_ids"])
    if final_token_count > allowed_input_tokens:
        print(f"⚠️ Warning: final prompt still exceeds the budget ({final_token_count} > {allowed_input_tokens}), but it is already minimal")

    return final_prompt, next_segment, required_start


def analyze_with_model(model, tokenizer, prompt, max_new_tokens, enable_thinking=True):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )

    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generated = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
    )

    output_ids = generated[0][len(inputs.input_ids[0]):].tolist()
    # Separate the thinking part: keep the </think> tag for detection (skip_special_tokens=True would drop it)
    content = tokenizer.decode(output_ids, skip_special_tokens=False).strip()
    # Manually strip textual EOS/special tokens but keep </think>
    for eos_str in ['<|endoftext|>', '<|im_end|>', '<|end_of_text|>']:
        content = content.replace(eos_str, '').strip()
    if '</think>' in content:
        content = content[content.rfind('</think>') + len('</think>'):].strip()
    elif '<think>' in content:
        # Generation was cut off while thinking (max_new_tokens exhausted): drop the leading
        # <think> tag and try to find JSON in the remaining text
        content = content[content.find('<think>') + len('<think>'):].strip()
    return content


def extract_json(response_text):
    if "```json" in response_text:
        start = response_text.find("```json") + 7
        end = response_text.find("```", start)
        json_text = response_text[start:end].strip()
    elif "```" in response_text:
        start = response_text.find("```") + 3
        end = response_text.find("```", start)
        json_text = response_text[start:end].strip()
    else:
        json_text = response_text.strip()

    def try_parse(text):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to repair common JSON issues (e.g. LaTeX-style backslash escapes)
            try:
                fixed_text = text.replace("\\", "\\\\")
                for escape_seq in ['\\"', '\\n', '\\t', '\\r', '\\b', '\\f', '\\/', '\\\\']:
                    fixed_text = fixed_text.replace('\\\\' + escape_seq[1:], escape_seq)
                return json.loads(fixed_text)
            except:
                return None

    result = try_parse(json_text)
    if result is not None:
        return result

    # Fallback: find the first valid JSON object in the text (handles leaked thinking content)
    brace_start = json_text.find('{')
    if brace_start != -1:
        depth = 0
        for i, ch in enumerate(json_text[brace_start:], start=brace_start):
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    candidate = json_text[brace_start:i+1]
                    r = try_parse(candidate)
                    if r is not None:
                        return r
                    break

    print("⚠️  JSON parsing failed: could not parse JSON")
    print(f"Raw response:\n{json_text[:500]}")
    return None


def validate_event(result_json, next_segment_id, entries, required_start=None):
    if result_json is None or "event" not in result_json:
        return None, "JSON is missing the event field"

    event = result_json["event"]
    if not isinstance(event, dict):
        return None, "The event field has an invalid format"

    if "end_time" not in event:
        return None, "event is missing end_time"

    try:
        end_time = float(event["end_time"])
    except (TypeError, ValueError):
        return None, "end_time must be a number"

    tolerance = 1e-1

    pending_segments = [e for e in entries if e["type"] == "segment"]
    pending_segments.sort(key=lambda s: s["start"])

    start_index = next(
        (idx for idx, seg in enumerate(pending_segments) if seg["segment_id"] == next_segment_id),
        None,
    )
    if start_index is None:
        return None, f"segment {next_segment_id} has already been used or does not exist"

    if required_start is None:
        required_start = pending_segments[start_index]["start"]

    if end_time <= required_start + tolerance:
        return None, f"end_time ({end_time:.1f}s) must be greater than the event start {required_start:.1f}s"

    used_entries = []
    current_time = required_start
    matched_boundary = False

    for seg in pending_segments[start_index:]:
        seg_start = seg["start"]
        seg_end = seg["end"]

        # Coverage must start at required_start; consecutive segments may overlap
        if not used_entries:
            # First segment: it only needs to end after required_start
            if seg_end <= required_start + tolerance:
                continue  # skip segments that are already fully covered
        else:
            # Later segments: overlap is allowed (start may precede current_time), gaps are not
            if seg_start > current_time + tolerance:
                return None, (
                    f"Segment {seg['segment_id']} starts at {seg_start:.1f}s, after the previous segment ends at {current_time:.1f}s; there is a gap"
                )

        used_entries.append(seg)
        current_time = seg_end

        if abs(end_time - seg_end) <= tolerance:
            matched_boundary = True
            end_time_aligned = seg_end
            break
        if end_time < seg_end - tolerance:
            return None, (
                f"Event end time {end_time:.1f}s falls inside segment {seg['segment_id']}; align it to the segment boundary {seg_end:.1f}s"
            )

    if not matched_boundary:
        return None, f"Event end time {end_time:.1f}s is beyond the remaining segments"

    segment_ids = [seg["segment_id"] for seg in used_entries]

    event["start_time"] = required_start
    event["end_time"] = end_time_aligned
    event.setdefault("title", f"Event covering {required_start:.1f}s-{end_time_aligned:.1f}s")
    event.setdefault("summary", "")
    event.setdefault("detailed_description", event.get("summary", ""))
    # event.setdefault("key_clues", [])

    reasoning = result_json.get("reasoning", "")

    return {
        "event": event,
        "segments": used_entries,
        "segments_used": segment_ids,
        "reasoning": reasoning,
    }, None


def replace_segments_with_event(entries, event_info, event_id):
    event = event_info["event"]
    segments = event_info["segments"]

    positions = [entries.index(seg) for seg in segments]
    first_pos = positions[0]

    for pos in reversed(positions):
        entries.pop(pos)

    event_entry = {
        "type": "event",
        "event_id": event_id,
        "title": event["title"],
        "start": event["start_time"],
        "end": event["end_time"],
        "summary": event["summary"],
        "detailed_description": event.get("detailed_description", event["summary"]),
        # "key_clues": event.get("key_clues", []),
        "segments_used": event_info["segments_used"],
        "reasoning": event_info["reasoning"],
    }

    entries.insert(first_pos, event_entry)
    return event_entry


def run_analysis(model, tokenizer, entries, segment_map, max_new_tokens, enable_thinking=True, events=None, progress_callback=None):
    if events is None:
        events = []

    seg_start = time.time()
    detail_time_total = 0.0
    iteration = 0

    if events:
        for event in events:
            if not (event.get("detailed_description") and str(event.get("detailed_description")).strip()):
                success, _, duration = generate_detail_for_event(
                    model,
                    tokenizer,
                    event,
                    segment_entries=None,
                    segment_map=segment_map,
                    max_new_tokens=max_new_tokens,
                    enable_thinking=enable_thinking,
                )
                detail_time_total += duration
                if progress_callback:
                    progress_callback(events, completed=False)

    carryover_feedback = None
    while any(e["type"] == "segment" for e in entries):
        iteration += 1
        print("-" * 70)
        print(f"Starting event-generation iteration {iteration}")

        iteration_start = time.time()
        attempts = 0
        next_segment = None
        result = None
        error = None

        attempt_feedback = carryover_feedback
        carryover_feedback = None

        while attempts < 5:
            prompt, next_segment, required_start = build_iteration_prompt(
                entries, events, tokenizer, max_new_tokens, attempt_feedback
            )
            if prompt is None:
                break

            response = analyze_with_model(model, tokenizer, prompt, max_new_tokens, enable_thinking=enable_thinking)
            response_json = extract_json(response)
            result, error = validate_event(
                response_json,
                next_segment["segment_id"],
                entries,
                required_start=required_start,
            )

            if result is not None:
                break

            attempts += 1
            attempt_feedback = error or "Ensure the event ends on a valid segment boundary and list time_nodes aligned with those boundaries."
            print(f"  Attempt {attempts} failed: {attempt_feedback}")

        if result is None:
            print(f"⚠️  Too many failed attempts in this iteration; marking segment {next_segment['segment_id']} as skipped: {error}")
            next_seg_entry = next(e for e in entries if e["type"] == "segment")
            next_seg_entry["type"] = "segment_skipped"
            continue

        event_id = len(events) + 1
        event_entry = replace_segments_with_event(entries, result, event_id)
        events.append(event_entry)

        print(f"✓ Generated event {event_id}: {event_entry['title']}")
        print(f"  Time: {event_entry['start']:.1f}s - {event_entry['end']:.1f}s")

        success, seg_count, detail_duration = generate_detail_for_event(
            model,
            tokenizer,
            event_entry,
            segment_entries=result.get("segments"),
            segment_map=segment_map,
            max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
        )
        detail_time_total += detail_duration

        if success:
            print(f"  Detailed description generated (covering {seg_count} segments)")
        else:
            print("  ⚠️ Failed to generate a detailed description")

        if event_entry.get("reasoning"):
            print(f"  Reasoning: {event_entry['reasoning']}")

        if seg_count == 1:
            remaining_segments = [e for e in entries if e["type"] == "segment"]
            if remaining_segments:
                next_seg = remaining_segments[0]
                carryover_feedback = (
                    f"The previous event (Event {event_id}) covered only segment {result['segments_used'][0]}. "
                    f"Examine segment {next_seg['segment_id']} starting at {next_seg['start']:.1f}s; if it continues the same storyline, extend the next event before stopping."
                )

        if progress_callback:
            progress_callback(events, completed=False)

        iteration_duration = time.time() - iteration_start
        print(f"  Elapsed: {iteration_duration:.2f} s")

    segmentation_time = time.time() - seg_start
    return events, entries, {
        "segmentation_time_seconds": segmentation_time,
        "detail_time_seconds": detail_time_total,
    }


def build_event_detail_prompt(event, segment_text, visual_only=False):
    # NOTE: currently not called by the pipeline (event details are composed
    # deterministically in generate_detail_for_event); kept for reference.
    narrative_hint = (
        "visuals, transitions, and timing cues"
        if visual_only
        else "visuals, speech, transitions, and timing cues"
    )
    return f"""You are preparing detailed documentation for a video event.

Event information:
- Event ID: {event['event_id']}
- Title: {event['title']}
- Time range: {event['start']:.1f}s - {event['end']:.1f}s

Relevant segment descriptions:
{segment_text}

Please provide a JSON object with the following keys:
{{
  "summary": "1-2 sentence concise summary",
  "detailed_description": "Multi-sentence detailed narrative describing {narrative_hint}"
}}

Do not include any text outside the JSON.
"""
# Removed key_clues generation from prompt


def gather_event_segments(event_entry, segment_entries, segment_map):
    segments = []
    if segment_entries:
        for seg in segment_entries:
            segments.append({
                "segment_id": seg["segment_id"],
                "start": seg.get("start", seg.get("start_time")),
                "end": seg.get("end", seg.get("end_time")),
                "description": seg.get("description", ""),
            })
    elif segment_map:
        for seg_id in event_entry.get("segments_used", []):
            seg = segment_map.get(seg_id)
            if not seg:
                continue
            segments.append({
                "segment_id": seg_id,
                "start": seg.get("start", seg.get("start_time")),
                "end": seg.get("end", seg.get("end_time")),
                "description": seg.get("description", ""),
            })
    return segments


def generate_detail_for_event(model, tokenizer, event_entry, segment_entries, segment_map, max_new_tokens, enable_thinking=True):
    segments = gather_event_segments(event_entry, segment_entries, segment_map)
    if not segments:
        return False, 0, 0.0

    detail_lines = []
    summary_parts = []
    # key_clues = []

    for idx, seg in enumerate(segments, start=1):
        start = seg.get("start")
        end = seg.get("end")
        desc = (seg.get("description", "") or "").strip()
        if start is None or end is None:
            continue

        connector = "First" if idx == 1 else "Next" if idx == 2 else "Then" if idx == 3 else "Afterwards"
        detail_line = f"{idx}. {connector}, from {start:.1f}s to {end:.1f}s, {desc}"
        detail_lines.append(detail_line)

        sentence = desc.split(".")[0].strip()
        if sentence:
            summary_parts.append(sentence if sentence.endswith(".") else sentence + ".")
        else:
            summary_parts.append(desc)

        # key_clues.append(f"SEG {seg['segment_id']}: {desc}")

    if not detail_lines:
        return False, 0, 0.0

    detailed_description = " ".join(detail_lines)
    summary_text = " ".join(summary_parts)
    summary_text = summary_text.strip()

    event_entry["detailed_description"] = detailed_description
    event_entry["summary"] = summary_text
    # event_entry["key_clues"] = key_clues[:3]

    return True, len(detail_lines), 0.0


def generate_event_details(model, tokenizer, events, original_segments, max_new_tokens, enable_thinking=True, progress_callback=None):
    if not events:
        return {"description_time_seconds": 0.0}

    start_time = time.time()
    segment_map = {seg["segment_id"]: seg for seg in original_segments}

    for event in events:
        detailed = event.get("detailed_description")
        if detailed and str(detailed).strip():
            continue

        success, _, _ = generate_detail_for_event(
            model,
            tokenizer,
            event,
            segment_entries=None,
            segment_map=segment_map,
            max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
        )
        if success and progress_callback:
            progress_callback(events, completed=False)

    duration = time.time() - start_time
    return {"description_time_seconds": duration}


def build_inter_event_prompt(events):
    if not events:
        return None

    lines = []
    for evt in events:
        lines.append(
            f"Event {evt['event_id']}: {evt['title']} ({evt['start']:.1f}s - {evt['end']:.1f}s)\n"
            f"  Summary: {evt['summary']}\n"
            # f"  Key clues: {', '.join(evt.get('key_clues', [])) if evt.get('key_clues') else 'N/A'}\n"
        )

    prompt = f"""You have generated the following chronological events for a video:

{''.join(lines)}

Now identify high-level relationships between these events.

Return ONLY a JSON object with this structure:

{{
  "inter_event_clues": [
    {{
      "clue": "Description of a key relationship or transition",
      "related_events": [event_id_1, event_id_2, ...]
    }}
  ],
  "overall_narrative": "1-2 sentence summary describing the overall flow across all events"
}}

Guidelines:
- Focus on how events connect, transition, or build upon each other.
- Each clue should reference at least two related event ids.
- Do not include extra commentary outside the JSON.
"""

    return prompt


def generate_inter_event_clues(model, tokenizer, events, max_new_tokens, enable_thinking=True):
    prompt = build_inter_event_prompt(events)
    if prompt is None:
        return {"inter_event_clues": [], "overall_narrative": ""}

    # Fixed maximum-length budget
    allowed_input_tokens = MAX_MODEL_LENGTH - max_new_tokens - SAFETY_MARGIN
    token_count = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])

    if token_count > allowed_input_tokens:
        print("⚠️  Inter-event prompt exceeded token limit; using only event titles and time ranges.")
        trimmed_events = []
        for evt in events:
            trimmed_events.append({
                **evt,
                "summary": "",
                "detailed_description": "",
            })
        prompt = build_inter_event_prompt(trimmed_events)

    response = analyze_with_model(model, tokenizer, prompt, max_new_tokens, enable_thinking=enable_thinking)
    json_result = extract_json(response)

    if json_result is None:
        print("⚠️  Failed to generate inter-event clues; returning an empty result")
        return {"inter_event_clues": [], "overall_narrative": ""}

    json_result.setdefault("inter_event_clues", [])
    json_result.setdefault("overall_narrative", "")
    return json_result


def check_timeline(events, video_duration):
    issues = []
    if not events:
        issues.append("No events were generated")
        return issues

    events_sorted = sorted(events, key=lambda e: e["start"])

    if abs(events_sorted[0]["start"]) > 0.1:
        issues.append(f"The first event does not start at 0s (start={events_sorted[0]['start']:.1f}s)")

    for a, b in zip(events_sorted, events_sorted[1:]):
        if a["end"] > b["start"] + 1e-3:
            issues.append(
                f"Event {a['event_id']} ({a['end']:.1f}s) overlaps event {b['event_id']} ({b['start']:.1f}s)"
            )
        elif b["start"] - a["end"] > 1e-3:
            issues.append(
                f"Gap of {b['start'] - a['end']:.1f}s between event {a['event_id']} ({a['end']:.1f}s) and event {b['event_id']} ({b['start']:.1f}s)"
            )

    last_end = events_sorted[-1]["end"]
    if abs(last_end - video_duration) > 1.0:
        issues.append(
            f"The last event does not reach the end of the video (end={last_end:.1f}s, video={video_duration:.1f}s)"
        )

    return issues


def main():
    parser = argparse.ArgumentParser(description="Iterative video event analysis (the full timeline is provided at every iteration)")
    parser.add_argument("--input", required=True, help="Input segment-description file (JSON)")
    parser.add_argument("--output-dir", default="work/construction/event_analysis", help="Output directory")
    parser.add_argument("--output", default=None, help="Explicit output file path (takes precedence over --output-dir + --output-suffix)")
    parser.add_argument("--model", default="Qwen/Qwen3.5-27B", help="Text LLM (Hugging Face id or local path)")
    parser.add_argument("--max-new-tokens", type=int, default=32768, help="Maximum number of new tokens to generate per iteration (thinking mode needs a large budget)")
    parser.add_argument("--output-suffix", default="iterative_events", help="Output file name suffix (appended to the input file stem)")
    parser.add_argument("--thinking", dest="enable_thinking", action="store_true", help="Enable thinking mode (default)")
    parser.add_argument("--no-thinking", dest="enable_thinking", action="store_false", help="Disable thinking mode")
    parser.add_argument("--visual-only", action="store_true",
                        help="Use the visual-only prompt wording (no speech) for the visual-only split")
    parser.set_defaults(enable_thinking=True)

    args = parser.parse_args()

    overall_start = time.time()

    input_path = Path(args.input)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path = output_path.parent / f"{output_path.stem}_progress.json"
    else:
        os.makedirs(args.output_dir, exist_ok=True)
        output_basename = f"{input_path.stem}_{args.output_suffix}"
        output_path = Path(args.output_dir) / f"{output_basename}.json"
        progress_path = Path(args.output_dir) / f"{output_basename}_progress.json"

    print("=" * 70)
    print("Iterative video event analysis")
    print("=" * 70)
    print(f"Input file: {args.input}")
    print(f"Output file: {output_path}")
    print(f"Model: {args.model} (thinking={args.enable_thinking}, visual_only={args.visual_only})")
    print()

    data = load_video_descriptions(args.input)
    descriptions = data["_normalized_descriptions"]

    if not descriptions:
        print(f"✗ Error: the video description is empty (0 segments); regenerate the description file first: {args.input}")
        sys.exit(1)

    video_duration = descriptions[-1]["end_time"]

    print(f"✓ Loaded {len(descriptions)} segment descriptions, video duration {video_duration:.1f}s")

    entries = build_timeline_entries(descriptions)
    segment_map = {seg["segment_id"]: seg for seg in descriptions}

    resume_events = []
    if progress_path.exists():
        try:
            with open(progress_path, "r", encoding="utf-8") as f:
                progress_state = json.load(f)
            stored_mode = progress_state.get("enable_thinking", args.enable_thinking)
            stored_suffix = progress_state.get("output_suffix", args.output_suffix)
            if stored_mode != args.enable_thinking or stored_suffix != args.output_suffix:
                print("⚠️  The progress file uses a different thinking mode or output suffix; ignoring it and starting from scratch")
                stored_events = []
            else:
                stored_events = progress_state.get("events", [])
            if stored_events:
                print(f"✓ Found a progress file; resuming {len(stored_events)} events")
                for evt_data in stored_events:
                    evt_entry = copy.deepcopy(evt_data)
                    evt_entry.setdefault("type", "event")
                    seg_ids = evt_entry.get("segments_used", [])
                    indices = []
                    for seg_id in seg_ids:
                        for idx, entry in enumerate(entries):
                            if entry["type"] == "segment" and entry["segment_id"] == seg_id:
                                indices.append(idx)
                                break
                    if indices:
                        first_idx = min(indices)
                        for idx in sorted(indices, reverse=True):
                            entries.pop(idx)
                        entries.insert(first_idx, evt_entry)
                    resume_events.append(evt_entry)
            else:
                print("✓ Progress file is empty; starting from scratch")
        except Exception as exc:
            print(f"⚠️  Could not read the progress file; ignoring it and starting from scratch: {exc}")
    else:
        print("✓ No progress file found; starting from scratch")

    resume_count = len(resume_events)

    def save_progress(events_list, completed=False):
        events_copy = copy.deepcopy(events_list)
        state = {
            "events": events_copy,
            "completed": completed,
            "timestamp": time.time(),
            "enable_thinking": args.enable_thinking,
            "output_suffix": args.output_suffix,
            "model": args.model,
        }
        with open(progress_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print(f"Loading model {args.model} ...")
    print("=" * 70)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    print("✓ Model loaded")

    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        allocated = torch.cuda.memory_allocated(idx) / 1024**3
        print(f"  GPU {idx}: {allocated:.2f}GB / {props.total_memory / 1024**3:.2f}GB")
    print()

    events, final_entries, seg_info = run_analysis(
        model,
        tokenizer,
        entries,
        segment_map,
        args.max_new_tokens,
        enable_thinking=args.enable_thinking,
        events=resume_events,
        progress_callback=save_progress,
    )

    save_progress(events, completed=False)

    detail_info = generate_event_details(
        model,
        tokenizer,
        events,
        descriptions,
        args.max_new_tokens,
        enable_thinking=args.enable_thinking,
        progress_callback=save_progress,
    )

    save_progress(events, completed=False)

    print("Generating inter-event clues...")
    inter_event_start = time.time()
    inter_event = generate_inter_event_clues(model, tokenizer, events, args.max_new_tokens, enable_thinking=args.enable_thinking)
    inter_event_time = time.time() - inter_event_start

    issues = check_timeline(events, video_duration)

    metadata = {
        "input_file": args.input,
        "model": args.model,
        "enable_thinking": args.enable_thinking,
        "output_suffix": args.output_suffix,
        "video_duration": video_duration,
        "num_events": len(events),
        "issues": issues,
        "segmentation_time_seconds": seg_info.get("segmentation_time_seconds", 0.0),
        "description_time_seconds": seg_info.get("detail_time_seconds", 0.0) + detail_info.get("description_time_seconds", 0.0),
        "inter_event_time_seconds": inter_event_time,
        "total_time_seconds": time.time() - overall_start,
        "resumed_event_count": resume_count,
    }

    sanitized_events = []
    for evt in events:
        evt_copy = copy.deepcopy(evt)
        evt_copy.pop("segments_used", None)
        sanitized_events.append(evt_copy)

    sanitized_timeline = []
    for entry in final_entries:
        entry_copy = copy.deepcopy(entry)
        if entry_copy.get("type") == "event":
            entry_copy.pop("segments_used", None)
        sanitized_timeline.append(entry_copy)

    output = {
        "metadata": metadata,
        "analysis": {
            "events": sanitized_events,
            "inter_event_clues": inter_event.get("inter_event_clues", []),
            "overall_narrative": inter_event.get("overall_narrative", ""),
        },
        "final_timeline": sanitized_timeline,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    save_progress(events, completed=True)

    if progress_path.exists():
        progress_path.unlink(missing_ok=True)

    print("=" * 70)
    print("Done!")
    print(f"✓ Generated {len(events)} events")
    if issues:
        print(f"⚠️  Detected {len(issues)} issues:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("✓ Timeline fully covered, no overlaps or gaps")
    print(f"Output file: {output_path}")
    print(f"Total time: {metadata['total_time_seconds']:.2f} s")


if __name__ == "__main__":
    main()


