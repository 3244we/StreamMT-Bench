#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract two-level knowledge triples from event summaries.

Pipeline:
1. Fine-grained: split the summary into sentences and slide a window over them to extract action-level triples.
2. Event-level: extract global triples from the whole summary.
3. Two-stage disambiguation:
   - Stage 1: intra-event disambiguation (entities within one event are disambiguated against each other)
   - Stage 2: global comparison (against all global entities, in batches)
4. Output: triples for all events + global entity bank + global relation bank
"""

from __future__ import annotations

import argparse
import json
import os
import re
import textwrap
import time
from pathlib import Path
from typing import Dict, List, Tuple, Iterable, Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Import the global disambiguation cache manager
try:
    from global_disamb_manager import GlobalDisambCache
    GLOBAL_CACHE_AVAILABLE = True
except ImportError:
    print("⚠️  global_disamb_manager.py not found; global disambiguation cache is unavailable")
    GLOBAL_CACHE_AVAILABLE = False
    GlobalDisambCache = None


SYSTEM_MESSAGE = (
    "You are a structured extraction assistant. "
    "Always respond with strictly valid JSON that matches the requested schema. "
    "Never include natural language outside the JSON. "
    "If you need to think, do it silently; do NOT emit <think> tags or explanations."
)


TRIPLE_FORMAT_HINT = """
=== TASK ===
Extract knowledge triples: (Subject Entity, Relation, Object Entity)
Representing semantic relationships between "who/what" and "who/what" in video narrative.
Entity and relation vocabularies are OPEN; only categories and principles are constrained.

=== ENTITY DEFINITION ===
Entity = Any element in the video that can be identified or repeatedly referenced.

ENTITY TYPES (use numeric codes 1-7 to classify):
1. Physical Entity: people, creatures, objects, buildings, locations, natural environments
2. Abstract Concept: emotions, values, themes, rules, identities
3. Event/Process: actions, activities, accidents, long-term processes, social-psychological events
   (Default: use as relation; promote to entity only when the event itself needs further description or multi-reference)
4. Attribute/State: color, size, posture, expression, damage state, role state
   (Usually as attribute value; can be entity when the attribute itself is the subject of discussion)
5. Spatiotemporal Unit: time points, time intervals, shot segments, screen regions, directions
6. Collective/System: groups, crowds, teams, organizations, institutional systems
7. Media Element: video segments, camera, subtitles, narration, titles, UI elements, icons, background music, sound effects, scoreboard, scoreline

ENTITY PRINCIPLES:
- Prefer using noun phrases directly from the text as entity names (open vocabulary)
- Granularity can vary (coarse: "red car" vs fine: "the red car on the left"), but maintain consistency within a batch
- Only split attributes into separate triples when there's an explicit attribute statement (e.g., "X is Y color", "X becomes Y")

=== RELATION DEFINITION ===
Relation = Semantic connection between two entities.

RELATION TYPES:
1. Action: who does what to whom - operations, movements, communication, non-verbal actions
2. State/Attribution: who has what feature/state/composition - type-of, has, part-whole, current state
3. Causal: causes, enables, prevents, for purpose of, results in
4. Temporal: before, after, contains, during, simultaneous, flashback
5. Spatial: position, direction, distance, topology, foreground/background
6. Social: identity roles, affiliation, cooperation, opposition, kinship/friendship
7. Cognitive: perceive, attend to, know/not know, like/fear, intend, decide
8. Discourse/Meta: narration explains scene, subtitle matches dialogue, editing contrast, music reinforces emotion

RELATION PRINCIPLES:
- Each triple expresses ONE atomic relation
- If a sentence contains multiple relations (action + cause + time), split into multiple triples
- Same entity pair can have multiple different relation types
- Event semantics: default use Action relation; only create Event entity when describing internal structure or multi-reference

=== EXTRACTION PRINCIPLES ===
1. Atomicity: One triple = one basic relation
2. Evidence-based: All triples must be directly or strongly supported by text/visual content; no pure speculation
3. Minimal Sufficient Set: Extract only triples sufficient to express main narrative logic and key relationships; avoid over-annotation
4. Avoid Over-splitting: Don't decompose objects into excessive parts unless behavior/relation explicitly targets that part

=== OPERATIONAL GUIDELINES ===
1. Entity Consistency: If two mentions clearly refer to the same entity ("the red car", "that car", "this vehicle"), treat them as ONE entity. If uncertain, do NOT merge.

2. Pronouns & Ellipsis: Only resolve pronouns (he/she/it/they/this/that) when reference is UNAMBIGUOUS. If unclear, skip the triple rather than guess.

3. Ambiguity Handling: For vague mentions ("a car", "someone", "something"), use fuzzy entities ("a certain car", "someone") instead of arbitrarily assigning to specific entities. When highly ambiguous with no clues, skip the triple.

4. Negation: Only encode negation when text EXPLICITLY states it ("no one spoke", "player did not score"). Do NOT infer "X doesn't exist" just because X wasn't mentioned.

5. Subjectivity & Rhetoric: Prioritize objective facts (what happened, who interacted). Degree modifiers ("very", "extremely") usually don't need separate triples. Only create emotion/attitude relations when they're narratively significant.

6. Deduplication: Same entity pair + same relation meaning appearing multiple times → keep only ONE triple. If repeated with different certainty (possible → confirmed), keep the MORE CERTAIN/COMPLETE version.

7. Relation Direction Consistency: Maintain consistent direction for same relation types:
   - Actions: Agent → Patient (doer → receiver)
   - Causation: Cause → Effect
   - Do NOT mix "A helps B" and "B is helped by A" styles within same batch.

8. Importance Priority: Prioritize triples about CORE events, MAIN characters, KEY causality. Omit minor details when information is abundant. Better to extract fewer important triples than clutter with trivial ones.

9. Story vs. Media Layer: Distinguish:
   - Story-world facts (what characters actually did/said)
   - Media-layer presentation (what subtitle shows, what narration explains)
   Do NOT equate "subtitle says X" with "character said X" unless explicitly stated.

10. No Fabrication: Extract ONLY from what is explicitly stated or strongly implied. Do NOT fill in unstated characters, events, or motivations based on common sense.

=== OUTPUT FORMAT ===
Return JSON exactly in this form:
{{
  "triples": [
    {{"subject": "...", "subject_type": 1, "relation": "...", "object": "...", "object_type": 2}},
    ...
  ]
}}
- subject_type and object_type: Use numeric codes 1-7 based on ENTITY TYPES above
- Never include raw double quotes inside JSON string values; replace with single quotes or escape as \\\"
- If no triples exist, return {{ "triples": [] }}
- Output JSON only, no explanations.
"""

REPAIR_PROMPT = """The following text was supposed to be valid JSON for the schema above but it is invalid.
Please repair it and return ONLY valid JSON (no commentary).

Broken text:
<<<
{text}
>>>
"""


FINE_PROMPT = """You are extracting fine-grained knowledge triples from short snippets of video narration.

{triple_format}

Text:
\"\"\"{text}\"\"\"

FINE-GRAINED FOCUS:
- Concrete actions and physical interactions (Action relations)
- Immediate visual/auditory observations
- Momentary states, expressions, postures (State/Attribution relations)
- Direct spatial relationships within the scene (Spatial relations)
- Immediate cause-effect if explicit (Causal relations)

Keep triples atomic and evidence-based. Extract the minimal sufficient set for this snippet.
"""


# Paragraph-level extraction was removed; only fine-grained and event-level are kept


EVENT_PROMPT = """You are summarizing an entire event description as knowledge triples capturing the macro-level narrative structure.

Event metadata:
- Event ID: {event_id}
- Title: {title}
- Time range: {start:.1f}s - {end:.1f}s

{triple_format}

Full description:
\"\"\"{text}\"\"\"

EVENT-LEVEL FOCUS:
- Overarching themes and abstract concepts (Abstract Concept entities)
- Major state transitions or turning points (State/Attribution + Causal relations)
- High-level causality: what drives the event forward (Causal relations)
- Cognitive/psychological dynamics: intentions, decisions, realizations (Cognitive relations)
- Social structure and role dynamics (Social relations)
- Key outcomes and their significance
- Discourse/Meta relations if relevant (narration, editing, music effects)

Events/processes that are central to this segment should be modeled as Event entities with participant relations.
Extract minimal sufficient set; avoid redundancy with finer-level triples.

AVOID REDUNDANCY: Do NOT repeat specific actions or paragraph-level patterns; focus ONLY on:
- MACRO-level themes that unify the entire event
- CROSS-paragraph relationships and transitions
- Overall narrative arc and significance
"""


DISAMB_PROMPT = """You maintain a canonical list of {kind}s for a knowledge graph.

Existing {kind}s:
{existing}

New mentions:
{mentions}

Task:
- For EACH new mention, decide whether it matches an existing canonical {kind}.
- Only return entries that MATCH an existing canonical; omit unmatched ones to save tokens.
- If none match, return {{"results": []}}.

MATCH CRITERIA:
- Same referent: synonyms, abbreviations, variations, different granularity expressions referring to the same thing should MATCH
- Ignore case differences: "John" = "john" = "JOHN"
- Ignore brackets/parentheses variations: "New York City (NYC)" = "New York City" = "NYC" (if they refer to the same entity)
- Ignore punctuation variations: "twenty-first century" = "twenty first century"
- Preserve specificity: "John Smith" vs "John" are different unless context confirms they're the same person
- Preserve identifiers: names, numbers, unique attributes that distinguish entities
- For relations: match if semantically equivalent (e.g., "causes" ≈ "leads to" ≈ "results in")

DECISION:
- If match found → reuse the existing canonical string
- If no match → omit it from results (it will be kept as-is)

Answer ONLY with JSON:
{{
  "results": [
    {{"mention": "...", "match": true, "canonical": "..."}},
    ...
  ]
}}
"""


def load_model(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        use_fast=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )
    return tokenizer, model


def generate(model, tokenizer, user_prompt: str, max_new_tokens: int, temperature: float = 0.2, enable_thinking: bool = True) -> str:
    """Generate with the official Qwen chat template and strip thinking content automatically."""
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except Exception:
            text = f"{SYSTEM_MESSAGE}\nUser:\n{user_prompt}"
    else:
        text = f"{SYSTEM_MESSAGE}\nUser:\n{user_prompt}"

    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    print(".", end="", flush=True)  # progress dot
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

    # Separate thinking content: keep the </think> tag for detection (skip_special_tokens=True would also remove </think>)
    content = tokenizer.decode(output_ids, skip_special_tokens=False).strip()
    # Manually remove textual forms of EOS and other special tokens, but keep </think>
    for eos_str in ['<|endoftext|>', '<|im_end|>', '<|end_of_text|>']:
        content = content.replace(eos_str, '').strip()
    if '</think>' in content:
        content = content[content.rfind('</think>') + len('</think>'):].strip()
    elif '<think>' in content:
        # Model was truncated mid-thinking; drop the <think> prefix and return the rest
        content = content[content.find('<think>') + len('<think>'):].strip()
    return content


def extract_json_block(text: str) -> Dict[str, Any]:
    """Extract JSON from model output (thinking content is already stripped in generate())."""
    if "```json" in text:
        start = text.find("```json") + 7
        end = text.find("```", start)
        text = text[start:end].strip()
    elif "```" in text:
        start = text.find("```") + 3
        end = text.find("```", start)
        text = text[start:end].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        candidate = text[start:end + 1] if (start != -1 and end != -1 and end > start) else text
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            fixed = candidate.rstrip()
            diff_curly = fixed.count('{') - fixed.count('}')
            if diff_curly > 0:
                fixed += '}' * diff_curly
            diff_bracket = fixed.count('[') - fixed.count(']')
            if diff_bracket > 0:
                fixed += ']' * diff_bracket
            try:
                return json.loads(fixed)
            except json.JSONDecodeError:
                pass
        raise ValueError(f"Failed to parse model output: {text[:200]}")


def chunk_list(items: List[str], size: int) -> Iterable[List[str]]:
    for idx in range(0, len(items), size):
        yield items[idx: idx + size]


def unique_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def sentence_split(text: str) -> List[str]:
    pieces = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in pieces if p.strip()]


def build_windows(sentences: List[str], window_size: int, stride: int) -> List[str]:
    chunks = []
    idx = 0
    while idx < len(sentences):
        chunk = sentences[idx: idx + window_size]
        if not chunk:
            break
        chunks.append(" ".join(chunk))
        idx += stride
    return chunks


def split_paragraphs(text: str) -> List[str]:
    # detailed_description is structured as "1. First..."
    parts = re.split(r"(?=\d+\.\s)", text.strip())
    cleaned = [p.strip() for p in parts if p.strip()]
    return cleaned


def extract_triples(text: str, prompt_template: str, level: str, event_meta: Dict[str, Any],
                    chunk_id: str, model, tokenizer, max_new_tokens: int, max_retries: int = 3) -> List[Dict[str, Any]]:
    base_prompt = prompt_template.format(
        text=text,
        triple_format=TRIPLE_FORMAT_HINT,
        **event_meta,
    )
    
    error_history = []
    all_attempts = []
    
    for attempt in range(max_retries):
        if attempt == 0:
            prompt = base_prompt
        else:
            print(f"  ⟳ Retry {attempt+1}/{max_retries} (chunk={chunk_id})")
            error_context = "\n".join([
                f"[Attempt {i+1}] Error: {err['error']}\nOutput snippet: {err['output'][:150]}..."
                for i, err in enumerate(error_history)
            ])
            prompt = f"""{base_prompt}

---
⚠️ The previous {attempt} attempt(s) all failed:
{error_context}

Please check carefully and generate **complete, valid** JSON, making sure that:
1. All brackets and quotes are properly closed
2. Every triple has complete subject, relation, and object fields
3. Quotes inside strings use single quotes or are escaped
4. The output ends with }} and ]
"""
        
        try:
            raw = generate(model, tokenizer, prompt, max_new_tokens=max_new_tokens, enable_thinking=False)
            all_attempts.append(raw)
            data = extract_json_block(raw)
            # Parsed successfully; return the result
            if attempt > 0:
                print(f"  ✓ Retry succeeded (chunk={chunk_id})")
            break
        except (ValueError, json.JSONDecodeError) as e:
            error_history.append({
                "error": f"{type(e).__name__}: {str(e)}",
                "output": raw if 'raw' in locals() else "(no output)"
            })
            data = None
            continue
    
    # All retries failed; save a log and skip
    if data is None:
        debug_dir = Path(event_meta.get("debug_dir", "./outputs/logs"))
        debug_dir.mkdir(parents=True, exist_ok=True)
        debug_file = debug_dir / f"failed_chunk_{event_meta['event_id']}_{chunk_id}.txt"
        with debug_file.open("w", encoding="utf-8") as f:
            for i, attempt_output in enumerate(all_attempts):
                f.write(f"==== Attempt {i+1} ====\n")
                f.write(attempt_output)
                f.write("\n\n")
                if i < len(error_history):
                    f.write(f"Error: {error_history[i]['error']}\n\n")
        print(f"⚠️  Skipping unparseable chunk (event={event_meta['event_id']}, chunk={chunk_id}, retried {max_retries} times, see {debug_file})")
        return []
    triples = data.get("triples", [])
    results = []
    for triple in triples:
        if isinstance(triple, str):
            # Some models may return strings such as "None"; ignore them
            continue
        if not isinstance(triple, dict):
            # Unrecognized structure; skip to avoid errors
            continue
        subject = triple.get("subject", "")
        relation = triple.get("relation", "")
        obj = triple.get("object", "")
        subject_type = triple.get("subject_type", 1)  # defaults to 1 (Physical Entity)
        object_type = triple.get("object_type", 1)    # defaults to 1 (Physical Entity)
        
        subject = subject.strip() if isinstance(subject, str) else ""
        relation = relation.strip() if isinstance(relation, str) else ""
        obj = obj.strip() if isinstance(obj, str) else ""
        
        # Ensure the type is an integer in 1-7
        try:
            subject_type = int(subject_type)
            if not (1 <= subject_type <= 7):
                subject_type = 1
        except (ValueError, TypeError):
            subject_type = 1
        
        try:
            object_type = int(object_type)
            if not (1 <= object_type <= 7):
                object_type = 1
        except (ValueError, TypeError):
            object_type = 1
        
        if not (subject and relation and obj):
            continue
        results.append({
            "level": level,
            "chunk_id": chunk_id,
            "subject": subject,
            "subject_type": subject_type,
            "relation": relation,
            "object": obj,
            "object_type": object_type,
            "original_subject": subject,
            "original_relation": relation,
            "original_object": obj,
        })
    return results


def normalize_string(text: str) -> str:
    """Normalize format: collapse extra whitespace (keep original case for display)."""
    if text is None:
        return ""
    return re.sub(r"\s+", " ", text.strip())


def normalize_for_match(text: str) -> str:
    """Normalization for matching: collapse extra whitespace + lowercase."""
    return re.sub(r"\s+", " ", text.strip()).lower()


def infer_outputs_root(output_dir: Path, output_base: str) -> Path:
    """Infer the outputs/outputs_batch root from the actual output directory."""
    output_dir = Path(output_dir)
    if output_dir.parent.name in {"knowledge_graph", "key_entity_triples", "triples_sum"}:
        return output_dir.parent.parent
    return Path(output_base).parent


def intra_event_disambiguate(mentions: List[str],
                              model,
                              tokenizer,
                              kind: str,
                              max_new_tokens: int,
                              batch_size: int = 30) -> Dict[str, str]:
    """
    Stage 1: intra-event disambiguation - entities within the same event are disambiguated against each other
    
    Example: ["Messi", "Leo Messi", "Lionel Messi"] -> unified as "Lionel Messi"
    """
    normalized = [normalize_string(m) for m in mentions if normalize_string(m)]
    normalized = unique_preserve_order(normalized)
    if len(normalized) <= 1:
        return {m: m for m in normalized}
    
    mapping: Dict[str, str] = {}
    local_bank: Dict[str, List[str]] = {}  # temporary intra-event entity bank
    
    # Process in batches (if there are too many entities)
    for chunk in chunk_list(normalized, batch_size):
        # Reference the entities already disambiguated within this event
        existing_keys = list(local_bank.keys())
        existing_text = "\n".join(f"- {k}" for k in existing_keys) or "  (none)"
        mentions_text = "\n".join(f"- {m}" for m in chunk)
        
        # Note: "\u7ebd\u7ea6" below is the Chinese name of New York (a cross-language example);
        # it is kept as a Unicode escape so the prompt sent to the model is unchanged.
        prompt = f"""You are disambiguating {kind}s within a SINGLE event.

Existing {kind}s (already disambiguated in this event):
{existing_text}

New mentions (from the same event):
{mentions_text}

Task:
- For EACH new mention, decide if it matches an existing {kind} in THIS event.
- If multiple new mentions refer to the same thing, group them under ONE canonical name.
- Only return entries that actually need merging/matching (canonical ≠ mention, or merged with an existing/new mention). Mentions that stay as-is can be omitted; omitted = keep original.
- If NOTHING needs disambiguation, return {{"results": []}}.

MATCH CRITERIA:
- Same referent: synonyms, abbreviations, different languages (e.g., "New York" ≈ "NY" ≈ "\u7ebd\u7ea6")
- Ignore case differences: "John" = "john"
- Ignore brackets: "Microsoft Corporation (MSFT)" = "Microsoft Corporation" = "MSFT"
- For relations: semantic equivalence ("causes" ≈ "leads to")

Answer ONLY with JSON:
{{{{
  "results": [
    {{{{"mention": "...", "match": true/false, "canonical": "..."}}}},
    ...
  ]
}}}}
"""
        
        try:
            raw = generate(model, tokenizer, prompt, max_new_tokens=max_new_tokens, 
                          temperature=0.0, enable_thinking=False)
            data = extract_json_block(raw)
            results = data.get("results", [])
        except Exception:
            results = []
        
        for res in results:
            mention = normalize_string(res.get("mention", ""))
            canonical = normalize_string(res.get("canonical") or mention)
            if mention:
                mapping[mention] = canonical
                if canonical not in local_bank:
                    local_bank[canonical] = []
                if mention not in local_bank[canonical]:
                    local_bank[canonical].append(mention)
        
        # Ensure every mention has a mapping
        for mention in chunk:
            if mention not in mapping:
                mapping[mention] = mention
                if mention not in local_bank:
                    local_bank[mention] = [mention]
    
    return mapping


def batch_disambiguate(mentions: List[str],
                       bank: Dict[str, Dict[str, Any]],
                       kind: str,
                       model,
                       tokenizer,
                       max_new_tokens: int,
                       batch_size: int = 30,
                       max_refs: int = 150,
                       disamb_cache: Dict[str, str] = None) -> Dict[str, str]:
    """
    Two-stage disambiguation strategy (optimized):
    
    Stage 1: intra-event disambiguation - entities within the event are first disambiguated against each other
    Stage 2: global comparison - exact matching + LLM disambiguation (on demand)
    
    Optimizations:
    - Caching: avoid re-disambiguating the same mention
    - Exact-match pre-check: mentions that match directly skip the LLM
    - Early stopping: once a match is found, skip the remaining batches
    - Larger batches: fewer LLM calls
    """
    normalized = [normalize_string(m) for m in mentions if normalize_string(m)]
    normalized = unique_preserve_order(normalized)
    if not normalized:
        return {}
    
    # Initialize caches
    if disamb_cache is None:
        disamb_cache = {}
    
    # ========== Stage 1: intra-event disambiguation ==========
    print(f"      [Stage 1] Intra-event disambiguation: {len(normalized)} {kind}(s)", end="", flush=True)
    intra_mapping = intra_event_disambiguate(
        normalized, model, tokenizer, kind, max_new_tokens, batch_size=40
    )
    
    # Unique entities after intra-event disambiguation
    unique_after_intra = list(set(intra_mapping.values()))
    print(f" → {len(unique_after_intra)} unique")
    
    # ========== Stage 2: compare against the global bank ==========
    if not bank:
        # If the global bank is empty, all entities after intra-event disambiguation are new
        # Map them to themselves, initialize the bank, then continue with the cache-update logic (no early return)
        global_mapping: Dict[str, str] = {}
        for canonical in unique_after_intra:
            global_mapping[canonical] = canonical
            bank[canonical] = {"mentions": []}
        print(f"      [Stage 2] Global bank is empty; {len(unique_after_intra)} entities added directly as new entities")
    else:
        all_existing_keys = list(bank.keys())
        total_existing = len(all_existing_keys)
        print(f"      [Stage 2] Global comparison: {len(unique_after_intra)} unique entities vs {total_existing} global entities")
        
        # Build a normalized mapping (for exact matching)
        bank_normalized_to_original = {normalize_for_match(k): k for k in bank.keys()}
        
        # Step 1: cache lookup + exact matching (no LLM needed)
        global_mapping: Dict[str, str] = {}
        need_llm_disambig = []  # entities that need LLM disambiguation
        
        for mention in unique_after_intra:
            # 1.1 Check the cache
            if mention in disamb_cache:
                cached_canonical = disamb_cache[mention]
                # Verify that the cached canonical is still in the bank
                if normalize_for_match(cached_canonical) in bank_normalized_to_original:
                    global_mapping[mention] = bank_normalized_to_original[normalize_for_match(cached_canonical)]
                    continue
            
            # 1.2 Exact match (ignoring case, punctuation, brackets)
            mention_normalized = normalize_for_match(mention)
            if mention_normalized in bank_normalized_to_original:
                matched_canonical = bank_normalized_to_original[mention_normalized]
                global_mapping[mention] = matched_canonical
                disamb_cache[mention] = matched_canonical  # update cache
            else:
                # needs LLM disambiguation
                need_llm_disambig.append(mention)
        
        exact_match_count = len(unique_after_intra) - len(need_llm_disambig)
        print(f"        ├─ Cache hits + exact matches: {exact_match_count} (LLM skipped)")
        print(f"        └─ Need LLM disambiguation: {len(need_llm_disambig)}")
        
        # Step 2: LLM disambiguation (only for entities that need it)
        if not need_llm_disambig:
            print(f"        ✓ All matched exactly; no LLM needed")
        else:
            mention_batch_size = 30  # larger batch
            
            # Process the entities needing LLM disambiguation in batches
            for mention_batch_idx, mention_batch in enumerate(chunk_list(need_llm_disambig, mention_batch_size)):
                # Track which mentions have not been matched yet
                unmatched_mentions = set(mention_batch)
                
                # For this batch of mentions, iterate over all global entities (in batches)
                for existing_batch_idx, existing_chunk in enumerate(chunk_list(all_existing_keys, max_refs)):
                    if not unmatched_mentions:
                        # All mentions matched; exit early
                        break
                    
                    existing_text = "\n".join(f"- {k}" for k in existing_chunk)
                    mentions_text = "\n".join(f"- {m}" for m in unmatched_mentions)
                    
                    prompt = DISAMB_PROMPT.format(
                        kind=kind,
                        existing=existing_text,
                        mentions=mentions_text,
                    )
                    
                    try:
                        raw = generate(model, tokenizer, prompt, max_new_tokens=max_new_tokens,
                                      temperature=0.0, enable_thinking=False)
                        data = extract_json_block(raw)
                        results = data.get("results", [])
                    except Exception:
                        results = []
                    
                    # Process the matches returned by the model
                    for res in results:
                        mention = normalize_string(res.get("mention", ""))
                        if mention in unmatched_mentions:
                            is_match = res.get("match", False)
                            canonical = normalize_string(res.get("canonical") or mention)
                            # Verify: match succeeded and the canonical name is in the global bank
                            canonical_normalized = normalize_for_match(canonical)
                            if is_match and canonical_normalized in bank_normalized_to_original:
                                # match found
                                matched_canonical = bank_normalized_to_original[canonical_normalized]
                                global_mapping[mention] = matched_canonical
                                disamb_cache[mention] = matched_canonical  # update cache
                                unmatched_mentions.remove(mention)
                
                # Mentions still unmatched map to themselves
                for mention in unmatched_mentions:
                    global_mapping[mention] = mention
                    disamb_cache[mention] = mention  # cache new entity
                
                print(f".", end="", flush=True)
            
            print(f" LLM processing done", end="")
    
    # ========== Merge the two stage mappings ==========
    # original mention -> intra-event canonical -> global canonical
    final_mapping: Dict[str, str] = {}
    
    # Rebuild the normalized mapping (for deduplication checks)
    bank_normalized_to_original = {normalize_for_match(k): k for k in bank.keys()}
    
    for original_mention in normalized:
        intra_canonical = intra_mapping.get(original_mention, original_mention)
        global_canonical = global_mapping.get(intra_canonical, intra_canonical)
        
        # 🔧 Dedup fix: check whether the bank already has an entity with the same normalized form
        canonical_normalized = normalize_for_match(global_canonical)
        if canonical_normalized in bank_normalized_to_original:
            # Use the existing canonical from the bank (for consistency)
            existing_canonical = bank_normalized_to_original[canonical_normalized]
            final_mapping[original_mention] = existing_canonical
            
            # Update the mentions list
            if original_mention not in bank[existing_canonical]["mentions"]:
                bank[existing_canonical]["mentions"].append(original_mention)
        else:
            # New entity; add it to the bank
            final_mapping[original_mention] = global_canonical
            bank[global_canonical] = {"mentions": [original_mention]}
            # 🔧 Update the mapping (avoid duplicate checks in later iterations)
            bank_normalized_to_original[canonical_normalized] = global_canonical
    
    return final_mapping


def extract_event_triples(event: Dict[str, Any],
                          extract_model, extract_tokenizer,
                          window_size: int,
                          stride: int,
                          max_new_tokens: int,
                          debug_dir: Path = Path("./outputs/logs"),
                          progress_callback = None,
                          partial_result: Dict[str, Any] = None) -> Dict[str, Any]:
    event_meta = {
        "event_id": event["event_id"],
        "title": event["title"],
        "start": event["start"],
        "end": event["end"],
        "debug_dir": str(debug_dir),
    }
    # Use summary instead of detailed_description
    summary_text = event.get("summary", "")
    sentences = sentence_split(summary_text)
    fine_chunks = build_windows(sentences, window_size, stride)
    global_chunk = summary_text.strip()

    # Resume from a partial result (if any)
    triples: List[Dict[str, Any]] = []
    start_fine_idx = 0
    skip_fine = False
    skip_event = False
    
    if partial_result and isinstance(partial_result, dict):
        # Validate the basic structure of the partial result
        if partial_result.get("event_id") != event["event_id"]:
            print(f"  ⚠️  Warning: partial result event ID mismatch; starting from scratch")
            partial_result = None
        else:
            triples = partial_result.get("triples", [])
            if not isinstance(triples, list):
                print(f"  ⚠️  Warning: partial result has an invalid format; starting from scratch")
                triples = []
                partial_result = None
    
    if partial_result:
        stage = partial_result.get("stage", "fine_grained")
        
        if stage == "fine_grained":
            start_fine_idx = partial_result.get("fine_progress", 0)
            print(f"  ⟳ Resuming from checkpoint: fine-grained stage completed {start_fine_idx}/{len(fine_chunks)} windows, {len(triples)} triples so far")
        elif stage == "event":
            skip_fine = True
            print(f"  ⟳ Resuming from checkpoint: fine-grained done, starting event-level extraction, {len(triples)} triples so far")
        elif stage == "completed":
            # Extraction is fully done; return directly and continue with disambiguation
            return {
                "event_id": event["event_id"],
                "title": event["title"],
                "start": event["start"],
                "end": event["end"],
                "triples": triples,
            }

    if not skip_fine and len(fine_chunks) > 0:
        print(f"  → Fine-grained extraction: {len(fine_chunks)} windows")
        fine_start = time.time()
        processed_count = 0
        
        for idx, chunk in enumerate(fine_chunks):
            if idx < start_fine_idx:
                continue  # skip completed windows
            
            chunk_start = time.time()
            chunk_id = f"fine_{idx:03d}"
            chunk_triples = extract_triples(
                chunk,
                FINE_PROMPT,
                "fine",
                event_meta,
                chunk_id,
                extract_model,
                extract_tokenizer,
                max_new_tokens,
            )
            triples.extend(chunk_triples)
            chunk_time = time.time() - chunk_start
            processed_count += 1
            
            elapsed = time.time() - fine_start
            avg_time = elapsed / processed_count if processed_count > 0 else 0
            remaining = avg_time * (len(fine_chunks) - idx - 1)
            print(f"    [{idx+1}/{len(fine_chunks)}] +{len(chunk_triples)} triples, total: {len(triples)}, this window: {chunk_time:.1f}s, ETA: {remaining:.1f}s")
            
            # Save progress every 10 windows
            if progress_callback and (idx + 1) % 10 == 0:
                progress_callback({
                    "event_id": event["event_id"],
                    "stage": "fine_grained",
                    "fine_progress": idx + 1,
                    "triples": triples,
                })
                print(f"    💾 Progress saved (fine-grained: {idx+1}/{len(fine_chunks)})")

        fine_total_time = time.time() - fine_start
        print(f"  ✓ Fine-grained extraction done in {fine_total_time:.1f}s")
    else:
        print(f"  ✓ Fine-grained extraction already done (resumed from checkpoint)")
    
    # Save progress after fine-grained extraction and mark entry into the event-level stage
    if progress_callback and not skip_fine:
        progress_callback({
            "event_id": event["event_id"],
            "stage": "event",
            "triples": triples,
        })
        print(f"  💾 Fine-grained stage done, progress saved")
    
    if not skip_event and global_chunk:
        print(f"  → Event-level extraction")
        event_start = time.time()
        event_triples = extract_triples(
            global_chunk,
            EVENT_PROMPT,
            "event",
            event_meta,
            "event_full",
            extract_model,
            extract_tokenizer,
            max_new_tokens,
        )
        triples.extend(event_triples)
        event_time = time.time() - event_start
        print(f"    Event-level triples: +{len(event_triples)}, total: {len(triples)}, time: {event_time:.1f}s")
    elif skip_event:
        print(f"  ✓ Event-level extraction already done (resumed from checkpoint)")
    
    # Save progress once all extraction is done
    if progress_callback:
        progress_callback({
            "event_id": event["event_id"],
            "stage": "completed",
            "triples": triples,
        })
        print(f"  💾 Extraction stage complete, progress saved")

    print(f"  ✓ Event extraction done: {len(triples)} triples")

    return {
        "event_id": event["event_id"],
        "title": event["title"],
        "start": event["start"],
        "end": event["end"],
        "triples": triples,
    }


def disambiguate_event_triples(event_payload: Dict[str, Any],
                                 disamb_model, disamb_tokenizer,
                                 entity_bank: Dict[str, Dict[str, Any]],
                                 relation_bank: Dict[str, Dict[str, Any]],
                                 max_new_tokens: int = 1024,
                                 entity_cache: Dict[str, str] = None,
                                 relation_cache: Dict[str, str] = None):
    """Disambiguate entities and relations of extracted triples (with cache acceleration)."""
    triples = event_payload["triples"]
    if not triples:
        return event_payload
    
    # Initialize caches
    if entity_cache is None:
        entity_cache = {}
    if relation_cache is None:
        relation_cache = {}
    
    disamb_start = time.time()
    
    print(f"  → Entity disambiguation (subjects)")
    subj_start = time.time()
    subject_map = batch_disambiguate(
        [t["subject"] for t in triples],
        entity_bank,
        "entity",
        disamb_model,
        disamb_tokenizer,
        max_new_tokens=max_new_tokens,
        disamb_cache=entity_cache,
    )
    subj_time = time.time() - subj_start
    print(f"    Disambiguated: {len(subject_map)} subject entities → {len(set(subject_map.values()))} canonical entities, time: {subj_time:.1f}s")
    
    print(f"  → Entity disambiguation (objects)")
    obj_start = time.time()
    object_map = batch_disambiguate(
        [t["object"] for t in triples],
        entity_bank,
        "entity",
        disamb_model,
        disamb_tokenizer,
        max_new_tokens=max_new_tokens,
        disamb_cache=entity_cache,
    )
    obj_time = time.time() - obj_start
    print(f"    Disambiguated: {len(object_map)} object entities → {len(set(object_map.values()))} canonical entities, time: {obj_time:.1f}s")
    
    print(f"  → Relation disambiguation")
    rel_start = time.time()
    relation_map = batch_disambiguate(
        [t["relation"] for t in triples],
        relation_bank,
        "relation",
        disamb_model,
        disamb_tokenizer,
        max_new_tokens=max(192, max_new_tokens // 2),
        disamb_cache=relation_cache,
    )
    rel_time = time.time() - rel_start
    print(f"    Disambiguated: {len(relation_map)} relations → {len(set(relation_map.values()))} canonical relations, time: {rel_time:.1f}s")

    resolved_triples = []
    for triple in triples:
        subj_norm = normalize_string(triple["subject"])
        obj_norm = normalize_string(triple["object"])
        rel_norm = normalize_string(triple["relation"])
        triple["subject"] = subject_map.get(subj_norm, subj_norm)
        triple["object"] = object_map.get(obj_norm, obj_norm)
        triple["relation"] = relation_map.get(rel_norm, rel_norm)
        resolved_triples.append(triple)
    
    disamb_total_time = time.time() - disamb_start
    print(f"  ✓ Disambiguation done: {len(resolved_triples)} triples, total time: {disamb_total_time:.1f}s")

    event_payload["triples"] = resolved_triples
    return event_payload


def load_progress(progress_path: Path):
    if not progress_path.exists():
        return None
    with progress_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_progress(progress_path: Path,
                  events_payload: List[Dict[str, Any]],
                  entity_bank: Dict[str, Dict[str, Any]],
                  relation_bank: Dict[str, Dict[str, Any]],
                  processed_event_ids: List[int],
                  current_event_partial: Dict[str, Any] = None,
                  entity_disamb_cache: Dict[str, str] = None,
                  relation_disamb_cache: Dict[str, str] = None):
    """Save progress, including the current event's partial result (window-level resume) + disambiguation caches."""
    payload = {
        "events": events_payload,
        "entity_bank": entity_bank,
        "relation_bank": relation_bank,
        "processed_event_ids": processed_event_ids,
    }
    if current_event_partial:
        payload["current_event_partial"] = current_event_partial
    if entity_disamb_cache:
        payload["entity_disamb_cache"] = entity_disamb_cache
    if relation_disamb_cache:
        payload["relation_disamb_cache"] = relation_disamb_cache
    
    with progress_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Extract knowledge triples from event summaries (fine-grained + event-level)")
    parser.add_argument("--input", required=True, help="Path to the event analysis JSON file")
    parser.add_argument("--output-dir", default=None, help="Output directory (takes precedence over --output-base; no subdirectory is created)")
    parser.add_argument("--output-base", default="outputs/triples_sum", help="Base output directory for triples; a subdirectory named after the input file is created automatically")
    parser.add_argument("--extract-model", default="Qwen/Qwen3.5-27B", help="Model (HF ID or local path) used for triple extraction")
    parser.add_argument("--disamb-model", default="Qwen/Qwen3.5-27B", help="Model (HF ID or local path) used for entity/relation disambiguation")
    parser.add_argument("--window-size", type=int, default=3, help="Number of sentences per fine-grained window")
    parser.add_argument("--stride", type=int, default=2, help="Stride of the fine-grained sliding window")
    parser.add_argument("--max-new-tokens", type=int, default=32768, help="Max new tokens for extraction (thinking mode needs more room)")
    parser.add_argument("--progress-file", default="event_triples_progress.json", help="Progress file name for resuming")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Ignore any existing progress file and start from scratch")
    parser.add_argument("--global-cache", help="Global disambiguation cache file (default: global/disamb_cache.json under the same outputs root as the output directory)")
    parser.add_argument("--no-global-cache", action="store_true", help="Disable the global disambiguation cache")
    parser.add_argument("--use-global-bank", action="store_true",
                        help="Import the global disambiguation cache for disambiguation; by default only the current video's local cache is used, but the global cache is still updated")
    parser.set_defaults(resume=True)
    args = parser.parse_args()

    input_path = Path(args.input)
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        input_stem = input_path.stem
        safe_stem = re.sub(r'[^\w\-_]', '_', input_stem)
        output_dir = Path(args.output_base) / safe_stem
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ Output directory: {output_dir}")
    outputs_root = infer_outputs_root(output_dir, args.output_base)
    default_global_cache = outputs_root / "global" / "disamb_cache.json"
    progress_path = output_dir / args.progress_file

    # If the final output exists and there is no unfinished progress file, skip
    final_output = output_dir / "event_triples.json"
    if final_output.exists() and not progress_path.exists():
        print(f"✓ Complete output already exists, skipping: {final_output}")
        return

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    events = data.get("analysis", {}).get("events", [])
    if not events:
        raise ValueError("No events found in the input file")

    print("✓ Loading extraction model:", args.extract_model)
    extract_tokenizer, extract_model = load_model(args.extract_model)

    # If the disambiguation model equals the extraction model, reuse the same instance to avoid loading it twice
    _disamb_same_as_extract = (args.disamb_model == args.extract_model)
    if _disamb_same_as_extract:
        print(f"✓ Disambiguation model is the same as the extraction model; reusing instance: {args.disamb_model}")
        disamb_tokenizer_preloaded = extract_tokenizer
        disamb_model_preloaded = extract_model
    else:
        disamb_tokenizer_preloaded = None
        disamb_model_preloaded = None

    print(f"\n{'='*70}")
    print(f"About to process {len(events)} events")
    if _disamb_same_as_extract:
        print(f"Disambiguation reuses the extraction model (same instance, not reloaded)")
    else:
        print(f"Disambiguation model will be loaded and released on demand for each event")
    print(f"{'='*70}\n")

    events_payload: List[Dict[str, Any]] = []
    entity_bank: Dict[str, Dict[str, Any]] = {}
    relation_bank: Dict[str, Dict[str, Any]] = {}
    processed_event_ids: List[int] = []
    debug_dir = output_dir / "failed_chunks"
    debug_dir.mkdir(parents=True, exist_ok=True)

    # Initialize disambiguation caches (reused across events to speed up disambiguation)
    entity_disamb_cache: Dict[str, str] = {}
    relation_disamb_cache: Dict[str, str] = {}
    
    # 🌍 By default the global cache is only updated at the end; it is imported for disambiguation only with --use-global-bank
    global_cache = None
    if GLOBAL_CACHE_AVAILABLE and not args.no_global_cache:
        try:
            cache_file = Path(args.global_cache) if args.global_cache else default_global_cache
            global_cache = GlobalDisambCache(cache_file)
            if args.use_global_bank:
                # Initialize local caches from the global cache
                entity_disamb_cache.update(global_cache.entity_cache)
                relation_disamb_cache.update(global_cache.relation_cache)
                print(f"✓ Imported from global cache for disambiguation: {len(entity_disamb_cache)} entities, {len(relation_disamb_cache)} relations\n")
            else:
                print(f"✓ Global cache loaded as update target (not used for disambiguation by default)\n")
        except Exception as e:
            print(f"⚠️  Failed to load global cache: {e}; using local caches only\n")
            global_cache = None

    current_event_partial = None
    if args.resume:
        progress_state = load_progress(progress_path)
        if progress_state:
            events_payload = progress_state.get("events", [])
            entity_bank = progress_state.get("entity_bank", {})
            relation_bank = progress_state.get("relation_bank", {})
            processed_event_ids = progress_state.get("processed_event_ids", [])
            current_event_partial = progress_state.get("current_event_partial")
            # Restore caches (merge rather than overwrite, keeping global cache contents)
            progress_entity_cache = progress_state.get("entity_disamb_cache", {})
            progress_relation_cache = progress_state.get("relation_disamb_cache", {})
            entity_disamb_cache.update(progress_entity_cache)
            relation_disamb_cache.update(progress_relation_cache)
            print(f"✓ Progress file found; restored {len(processed_event_ids)} events")
            print(f"  Disambiguation cache: {len(entity_disamb_cache)} entities, {len(relation_disamb_cache)} relations")
            if current_event_partial:
                print(f"  Found unfinished event {current_event_partial['event_id']}; resuming from checkpoint")

    processed_set = set(processed_event_ids)
    total_events = len(events)
    
    # Progress-saving callback
    def save_partial_progress(partial_data):
        save_progress(progress_path, events_payload, entity_bank, relation_bank, 
                     processed_event_ids, current_event_partial=partial_data,
                     entity_disamb_cache=entity_disamb_cache,
                     relation_disamb_cache=relation_disamb_cache)
    for idx, event in enumerate(events):
        if event["event_id"] in processed_set:
            print(f"—— Skipping event {event['event_id']} (already processed)")
            continue
        print(f"\n{'='*70}")
        print(f"Processing event {event['event_id']}/{total_events}: {event['title']}")
        print(f"Time range: {event['start']:.1f}s - {event['end']:.1f}s")
        print(f"{'='*70}")
        
        event_start_time = time.time()
        
        # Check for a partial result for this event
        partial_for_this_event = None
        if current_event_partial and current_event_partial.get("event_id") == event["event_id"]:
            partial_for_this_event = current_event_partial
        
        # Step 1: extract triples
        event_payload = extract_event_triples(
            event,
            extract_model,
            extract_tokenizer,
            window_size=args.window_size,
            stride=args.stride,
            max_new_tokens=args.max_new_tokens,
            debug_dir=debug_dir,
            progress_callback=save_partial_progress,
            partial_result=partial_for_this_event,
        )
        
        # Step 2: load the disambiguation model (reuse if identical to the extraction model, otherwise load on demand)
        if _disamb_same_as_extract:
            disamb_model = disamb_model_preloaded
            disamb_tokenizer = disamb_tokenizer_preloaded
        else:
            print(f"  ⟳ Loading disambiguation model: {args.disamb_model}")
            load_start = time.time()
            disamb_tokenizer, disamb_model = load_model(args.disamb_model)
            load_time = time.time() - load_start
            print(f"  ✓ Disambiguation model loaded in {load_time:.1f}s")
        
        # Step 3: disambiguation (cache-accelerated)
        event_payload = disambiguate_event_triples(
            event_payload,
            disamb_model,
            disamb_tokenizer,
            entity_bank,
            relation_bank,
            max_new_tokens=1024,
            entity_cache=entity_disamb_cache,
            relation_cache=relation_disamb_cache,
        )
        
        # Step 4: release the disambiguation model (only if it differs from the extraction model; otherwise released at the end)
        if not _disamb_same_as_extract:
            print(f"  ⟳ Releasing disambiguation model...")
            import gc
            del disamb_model
            del disamb_tokenizer
            torch.cuda.empty_cache()
            gc.collect()
            print(f"  ✓ Disambiguation model released")
        events_payload.append(event_payload)
        processed_event_ids.append(event["event_id"])
        processed_set.add(event["event_id"])
        save_progress(progress_path, events_payload, entity_bank, relation_bank, processed_event_ids,
                     entity_disamb_cache=entity_disamb_cache,
                     relation_disamb_cache=relation_disamb_cache)
        
        event_total_time = time.time() - event_start_time
        print(f"✓ Completed {len(processed_event_ids)}/{total_events} events, this event took {event_total_time:.1f}s")
        print(f"  Entity bank size: {len(entity_bank)}, relation bank size: {len(relation_bank)}")
        print(f"  Total triples so far: {sum(len(e['triples']) for e in events_payload)}\n")

    print(f"\n{'='*70}")
    print("Saving final results...")
    print(f"{'='*70}")
    
    events_payload_sorted = sorted(events_payload, key=lambda e: e["event_id"])
    total_triples = sum(len(e["triples"]) for e in events_payload_sorted)
    
    with (output_dir / "event_triples.json").open("w", encoding="utf-8") as f:
        json.dump({"events": events_payload_sorted}, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Event triples: {output_dir / 'event_triples.json'}")

    with (output_dir / "entity_bank.json").open("w", encoding="utf-8") as f:
        json.dump(entity_bank, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Entity bank: {output_dir / 'entity_bank.json'} ({len(entity_bank)} entities)")
    
    with (output_dir / "relation_bank.json").open("w", encoding="utf-8") as f:
        json.dump(relation_bank, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Relation bank: {output_dir / 'relation_bank.json'} ({len(relation_bank)} relations)")

    if progress_path.exists():
        progress_path.unlink()
        print(f"  ✓ Progress file removed")
    
    # 🌍 Save to the global disambiguation cache
    if global_cache:
        try:
            global_cache.update_from_local(entity_disamb_cache, relation_disamb_cache)
            video_id = input_path.stem  # use the file name as the video ID
            global_cache.save(video_id=video_id)
            print(f"  ✓ Global disambiguation cache updated: {global_cache.cache_file}")
            stats = global_cache.get_stats()
            print(f"    Global cache stats: {stats['entity_mappings']} entities, {stats['relation_mappings']} relations, {stats['videos_processed']} videos")
        except Exception as e:
            print(f"  ⚠️  Failed to save global cache: {e}")

    # Release models
    print(f"\nReleasing models...")
    import gc
    del extract_model
    del extract_tokenizer
    # If the disambiguation model differs from the extraction model, it was already released per event in the loop
    # If identical, the shared instance is released together with extract_model
    torch.cuda.empty_cache()
    gc.collect()
    print(f"✓ Models released")

    print(f"\n{'='*70}")
    print(f"✓ All done!")
    print(f"  Events processed: {len(events_payload_sorted)}")
    print(f"  Triples extracted: {total_triples}")
    print(f"  Canonical entities: {len(entity_bank)}")
    print(f"  Canonical relations: {len(relation_bank)}")
    print(f"  Output directory: {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
