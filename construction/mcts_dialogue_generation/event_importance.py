"""
Event importance scoring (LLM-based, with caching).

Importance is computed by comparing each event description with the overall video summary.
"""
import json
import hashlib
from pathlib import Path
from typing import Optional
from tqdm import tqdm


def calculate_event_importance_llm(
    events: dict,
    video_summary: str,
    llm_interface,
    cache_file: Optional[str] = None
) -> None:
    """
    Use the LLM to compute an importance score for each event.
    
    Args:
        events: {event_id: Event} dict
        video_summary: Overall video summary
        llm_interface: LLM interface
        cache_file: Cache file path
    """
    # Load cache
    cache = {}
    if cache_file and Path(cache_file).exists():
        with open(cache_file, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        if len(cache) > 0:
            print(f"✓ Loaded event importance cache: {len(cache)} events")
        else:
            print(f"⚠️  Cache file exists but is empty; recomputing all events")
    else:
        print(f"ℹ️  No cache file found; computing importance for all events")
    
    # Determine which events need (re)scoring
    to_calculate = []
    for eid, event in events.items():
        # Use the summary hash as part of the cache key
        event_text = event.description or event.summary or (event.title if hasattr(event, 'title') else '')
        cache_key = f"{eid}_{hashlib.md5(event_text.encode()).hexdigest()[:8]}"
        if cache_key in cache:
            event.importance_score = cache[cache_key]
        else:
            to_calculate.append((eid, event, cache_key))
    
    if not to_calculate:
        print(f"✓ All event importance scores are cached")
        return
    
    print(f"⏱️  Computing importance for {len(to_calculate)} events...")
    
    # Score events one by one
    for eid, event, cache_key in tqdm(to_calculate, desc="Event importance"):
        try:
            prompt = f"""You are analyzing a general video. Compare this specific event to the overall video summary and rate how important it is for understanding the main content of the video.

**Video Summary:**
{video_summary}

**Event {eid} Description:**
{event.description if event.description else event.summary}

**Task:** Rate the importance of this event on a scale of 0.0 to 1.0:
- 1.0: Critical mainline moment that is central to the video's main message or storyline
- 0.7-0.9: Very important moment that strongly supports or advances the main ideas
- 0.4-0.6: Supporting moment that provides helpful context but is not central
- 0.1-0.3: Minor or repetitive moment with little impact on the overall understanding
- 0.0: Completely negligible or irrelevant detail

IMPORTANT: Return ONLY the numeric score. Do NOT include any explanations.
Just output a single number between 0.0 and 1.0, for example: 0.85
"""
            # Debug: print part of the input to sanity-check the prompt (truncated to keep logs short)
            print(f"[Debug] Event {eid} prompt length: {len(prompt)} chars")
            print(f"[Debug] Event {eid} prompt head: {prompt[:200]!r}")
            
            response = llm_interface.call(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=100,  # Allow a slightly longer output to reduce unparseable truncations
                enable_thinking=False  # Disable thinking mode; output the score directly
            )
            print(f"[Debug] Event {eid} raw response: {response!r}")
            
            # Parse a bare number (lenient matching)
            import re
            # Extract any float in [0, 1], or a standalone 0/1
            score_match = re.search(r'\b([01]\.?\d*|0?\.\d+)\b', response.strip())
            if score_match:
                score = float(score_match.group(1))
                event.importance_score = max(0.0, min(1.0, score))
                cache[cache_key] = event.importance_score
            else:
                # Fallback: cache it too, to avoid recomputation
                event.importance_score = 0.5
                cache[cache_key] = 0.5
                print(f"  [Warning] Event {eid} could not parse LLM response; using default 0.5")
                print(f"            Raw LLM response: {response[:100]}")  # First 100 chars for debugging
                
        except Exception as e:
            print(f"  [Warning] Event {eid} importance calculation failed: {e}")
            event.importance_score = 0.5
            cache[cache_key] = 0.5  # Cache on exceptions too
    
    # Save cache
    if cache_file:
        Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache, f, indent=2)
        print(f"✓ Cache saved: {cache_file}")
