#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract knowledge triples involving key entities from the detailed event descriptions, and merge them with the earlier summary-based triples.

Pipeline:
1. Load the key entity list (top-N cross-event entities)
2. Load the triples previously extracted from summaries (as the base)
3. Run three-level extraction (fine-grained / paragraph / event) on each event's detailed_description
4. Filter: keep only triples whose subject or object is in the key entity list
5. Merge: combine the newly extracted triples with the summary triples
6. Annotate: mark which entities are key entities
7. Disambiguate: two-stage disambiguation (intra-event + global)
8. Resume: supports resuming after interruption
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import time
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any, Set, Iterable, Union
import fcntl  # for file locking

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

=== ENTITY DEFINITION ===
Entity = Any element in the video that can be identified or repeatedly referenced.

ENTITY TYPES:
1. Physical Entity: people, creatures, objects, buildings, locations, natural environments
2. Abstract Concept: emotions, values, themes, rules, identities
3. Event/Process: actions, activities, accidents, long-term processes
4. Attribute/State: color, size, posture, expression, damage state
5. Spatiotemporal Unit: time points, time intervals, shot segments
6. Collective/System: groups, crowds, teams, organizations
7. Media Element: video segments, camera, subtitles, UI elements

ENTITY TYPES (NUMERIC):
Each entity should be tagged with its type (1-7):
- subject_type: numeric type of subject entity
- object_type: numeric type of object entity

=== RELATION DEFINITION ===
Relation = Semantic connection between two entities.

RELATION TYPES:
1. Action: who does what to whom
2. State/Attribution: who has what feature/state
3. Causal: causes, enables, prevents
4. Temporal: before, after, during
5. Spatial: position, direction, distance
6. Social: identity roles, affiliation
7. Cognitive: perceive, know, intend
8. Discourse/Meta: narration, subtitle, editing

=== EXTRACTION PRINCIPLES ===
1. Atomicity: One triple = one basic relation
2. Evidence-based: All triples must be supported by text
3. Focus on KEY ENTITIES: Prioritize triples involving major characters, teams, and important objects
4. Entity Consistency: Use consistent names for same entities

=== OUTPUT FORMAT ===
Return JSON exactly in this form:
{{
  "triples": [
    {{
      "subject": "...", 
      "subject_type": 1-7,
      "relation": "...", 
      "object": "...",
      "object_type": 1-7
    }},
    ...
  ]
}}
"""


FINE_PROMPT = """You are extracting DETAILED and COMPREHENSIVE knowledge triples from short snippets of video narration.

⚠️ CRITICAL CONSTRAINT: ONLY extract triples where the subject OR object is one of these KEY ENTITIES:
{key_entities}

⚡ EFFICIENCY RULE: If this text does NOT mention ANY of the key entities above, return an empty JSON array [] immediately to save time.

{triple_format}

Text:
\"\"\"{text}\"\"\"

EXTRACTION GOAL: Extract ALL information related to KEY ENTITIES, including:
- Actions: ALL actions performed by or affecting KEY ENTITIES (not just concrete ones)
- States & Attributes: ALL properties, states, expressions, postures of KEY ENTITIES
- Relationships: ALL types of relationships involving KEY ENTITIES:
  * Spatial relationships (position, direction, distance)
  * Temporal relationships (before, after, during, simultaneous)
  * Social relationships (roles, affiliations, interactions)
  * Causal relationships (causes, enables, prevents, results in)
  * Cognitive aspects (perceives, knows, intends, decides, feels)
- Descriptions: Visual/auditory/behavioral descriptions of KEY ENTITIES
- Interactions: ALL interactions between KEY ENTITIES and other entities
- Context: Relevant contextual information about KEY ENTITIES

COMPREHENSIVENESS: Do NOT limit to specific relation types. Extract ALL meaningful information about KEY ENTITIES that appears in the text.

REMEMBER: 
1. If NO key entity appears in the text → return []
2. If key entities appear → extract ALL triples with at least one key entity (comprehensive extraction)
"""


PARAGRAPH_PROMPT = """You are extracting COMPREHENSIVE paragraph-level knowledge triples related to key entities.

⚠️ CRITICAL CONSTRAINT: ONLY extract triples where the subject OR object is one of these KEY ENTITIES:
{key_entities}

⚡ EFFICIENCY RULE: If this paragraph does NOT mention ANY of the key entities above, return an empty JSON array [] immediately to save time.

{triple_format}

Paragraph:
\"\"\"{text}\"\"\"

EXTRACTION GOAL: Extract ALL information about KEY ENTITIES at paragraph level, including:
- Patterns & Themes: Recurring patterns or themes involving KEY ENTITIES
- Social Dynamics: ALL social relationships, role dynamics, interactions of KEY ENTITIES
- Causality: ALL causal relationships (cause-effect, enablement, prevention) involving KEY ENTITIES
- Temporal Structure: Temporal relationships and sequences related to KEY ENTITIES
- Collective Behaviors: Group dynamics, team actions involving KEY ENTITIES
- State Changes: ALL transitions, transformations, changes in KEY ENTITIES
- Psychological/Cognitive: Intentions, decisions, emotions, thoughts of KEY ENTITIES
- Context & Background: Relevant contextual information about KEY ENTITIES
- Attributes & Properties: Sustained attributes or properties of KEY ENTITIES

COMPREHENSIVENESS: Extract ALL meaningful paragraph-level information about KEY ENTITIES. Do NOT limit to specific types.

AVOID REDUNDANCY: If information was already captured at fine-grained level, focus on AGGREGATED or DIFFERENT aspects.

REMEMBER: 
1. If NO key entity appears in the paragraph → return []
2. If key entities appear → extract ALL paragraph-level triples with at least one key entity
"""


EVENT_PROMPT = """You are extracting COMPREHENSIVE event-level knowledge triples about key entities across the entire event.

⚠️ CRITICAL CONSTRAINT: ONLY extract triples where the subject OR object is one of these KEY ENTITIES:
{key_entities}

⚡ EFFICIENCY RULE: If this event does NOT mention ANY of the key entities above, return an empty JSON array [] immediately to save time.

Event metadata:
- Event ID: {event_id}
- Title: {title}
- Time range: {start:.1f}s - {end:.1f}s

{triple_format}

Full description:
\"\"\"{text}\"\"\"

EXTRACTION GOAL: Extract ALL event-level information about KEY ENTITIES, including:
- Themes & Concepts: ALL overarching themes, abstract concepts related to KEY ENTITIES
- Major Transitions: ALL significant state changes, turning points of KEY ENTITIES
- Causality: ALL high-level causal relationships driving the event with KEY ENTITIES
- Cognitive/Psychological: ALL intentions, decisions, emotions, realizations of KEY ENTITIES
- Social Structure: ALL role dynamics, relationships, social interactions of KEY ENTITIES
- Outcomes & Significance: ALL outcomes, results, consequences for KEY ENTITIES
- Cross-paragraph Relationships: Relationships that span across different parts of the event
- Narrative Arc: Overall story development and progression of KEY ENTITIES
- Event Context: Background, setting, circumstances related to KEY ENTITIES
- Performance & Achievements: Actions, accomplishments, failures of KEY ENTITIES

COMPREHENSIVENESS: Extract ALL meaningful event-level information about KEY ENTITIES. This is a SUMMARY level but should be COMPLETE.

AVOID REDUNDANCY: Focus on information that provides EVENT-LEVEL perspective, not already covered at fine-grained level.

REMEMBER: 
1. If NO key entity appears in the event → return []
2. If key entities appear → extract ALL event-level triples with at least one key entity (comprehensive extraction)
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
- For relations: match ONLY if truly equivalent (e.g., "causes" ≈ "leads to", "have" ≈ "has")

CRITICAL RULES - DO NOT MERGE RELATIONS:
- NEVER merge relations with different semantic domains: "has" (possession) ≠ "controls" (control) ≠ "is in" (location)
- NEVER merge compound/specific relations into generic ones: "has score" ≠ "has", "is located in" ≠ "is in"
- NEVER merge relations describing different types of relationships: "contains" (containment) ≠ "maintains" (maintenance) ≠ "leads" (leadership)
- Keep relations with additional context SEPARATE: "maintains possession" ≠ "maintains", "has children" ≠ "has"
- When relations share a word but have different meanings, keep SEPARATE
- Default to KEEPING SEPARATE if uncertain about semantic equivalence

CRITICAL RULES - DO NOT MERGE ENTITIES:
- NEVER merge proper names into generic terms: "Lionel Messi" ≠ "Players", "Mbappé" ≠ "Players"
- NEVER merge individual entities into collective/group entities: person names ≠ team/group terms
- NEVER merge concrete actions into abstract concepts or unrelated entities: "goal" ≠ "Referee", "penalty kick" ≠ "Referee"
- NEVER merge specific roles into general categories: "goalkeeper" ≠ "Players" (unless same individual)
- NEVER merge entities with different context/modifiers: "Argentina" ≠ "Argentina's defense", "possession" ≠ "possession percentage"
- NEVER merge attributive/derived forms with base entity: "French team" ≠ "France", "attacking player" ≠ "attacker"
- Variations of the SAME entity should MATCH: "Messi" = "Lionel Messi" = "Leo Messi" (same person, different abbreviations)
- When in doubt about granularity mismatch, keep entities SEPARATE rather than merging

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
    """Generate with the official Qwen chat template."""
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
    print(".", end="", flush=True)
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


def extract_json_block(text: str) -> Union[Dict[str, Any], List[Any]]:
    """Extract JSON from model output (may be a dict or a list)."""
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


def normalize_string(text: str) -> str:
    """Normalize a string."""
    if text is None:
        return ""
    return re.sub(r"\s+", " ", text.strip())


def update_triples_from_banks(events_payload: List[Dict[str, Any]],
                               entity_bank: Dict[str, Dict],
                               relation_bank: Dict[str, Dict]) -> int:
    """
    🔄 Update all triples according to the current state of the bank,
    ensuring every mention maps to the canonical name of its group.
    
    Returns:
        Number of updated triples
    """
    # Build mapping: mention -> canonical
    def build_mapping(bank):
        mapping = {}
        for canonical, data in bank.items():
            mentions = data.get("mentions", {})
            if isinstance(mentions, dict):
                for mention in mentions.keys():
                    if mention:
                        mapping[mention] = canonical
            elif isinstance(mentions, list):
                for mention in mentions:
                    if mention:
                        mapping[mention] = canonical
            # Ensure the canonical maps to itself
            if canonical:
                mapping[canonical] = canonical
        return mapping
    
    entity_mapping = build_mapping(entity_bank)
    relation_mapping = build_mapping(relation_bank)
    
    updated_count = 0
    for event in events_payload:
        for triple in event.get("triples", []):
            # Get the current value (handle None)
            current_subj = triple.get("subject") or ""
            current_rel = triple.get("relation") or ""
            current_obj = triple.get("object") or ""
            
            # Look up the new canonical name
            new_subj = entity_mapping.get(current_subj, current_subj) if current_subj else ""
            new_rel = relation_mapping.get(current_rel, current_rel) if current_rel else ""
            new_obj = entity_mapping.get(current_obj, current_obj) if current_obj else ""
            
            # Update
            if new_subj != current_subj or new_rel != current_rel or new_obj != current_obj:
                updated_count += 1
                triple["subject"] = new_subj
                triple["relation"] = new_rel
                triple["object"] = new_obj
    
    return updated_count


def normalize_for_match(text: str) -> str:
    """Normalization for matching (remove bracketed content, unify case)."""
    if text is None:
        return ""
    # Remove brackets and their content
    text = re.sub(r'\([^)]*\)', '', text)
    # Collapse extra whitespace and lowercase
    text = re.sub(r'\s+', ' ', text.strip()).lower()
    return text


def infer_outputs_root(output_dir: Path, output_base: str) -> Path:
    """Infer the outputs/outputs_batch root from the actual output directory."""
    output_dir = Path(output_dir)
    if output_dir.parent.name in {"knowledge_graph", "key_entity_triples", "triples_sum"}:
        return output_dir.parent.parent
    return Path(output_base).parent


def get_key_entities_count(key_entity_file: Path) -> int:
    """
    Read the number of key entities from the key entity file.
    
    Args:
        key_entity_file: Path to the key entity file
    
    Returns: the number of key entities, or None if the file does not exist or lacks the field
    """
    if not key_entity_file.exists():
        return None
    
    try:
        with key_entity_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Prefer the key_entities_count field
        if "key_entities_count" in data:
            return data["key_entities_count"]
        
        # If that field is missing, fall back to the length of the key_entities list
        entities = data.get("key_entities", [])
        if entities:
            return len(entities)
        
        return None
    except Exception:
        return None


def load_key_entities(key_entity_file: Path) -> Tuple[List[str], Set[str]]:
    """
    Load the key entity list (reads all key entities output by step 2 directly; no further filtering).
    
    Args:
        key_entity_file: Path to the key entity file
    
    Returns: (entity_names, entity_names_normalized_set)
    """
    with key_entity_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    
    entities = data.get("key_entities", [])
    if not entities:
        print(f"⚠️ key_entities is empty or missing in the key entity file")
        return [], set()
    
    # Read all key entities from the file directly (step 2 already did the filtering)
    entity_names = [e["entity"] for e in entities]
    entity_names_normalized = {normalize_for_match(e) for e in entity_names}
    
    print(f"✓ Loaded {len(entity_names)} key entities (from the step 2 output)")
    for i, name in enumerate(entity_names[:10], 1):
        print(f"  {i}. {name}")
    if len(entity_names) > 10:
        print(f"  ... {len(entity_names)} in total")
    
    return entity_names, entity_names_normalized


def load_summary_triples(summary_triples_file: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    Load the triples previously extracted from summaries.
    Returns: (events_payload, entity_bank, relation_bank)
    """
    if not summary_triples_file.exists():
        print(f"⚠️  Summary triples file not found: {summary_triples_file}")
        return [], {}, {}
    
    with summary_triples_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    
    events_payload = data.get("events", [])
    
    # Load entity_bank and relation_bank
    entity_bank_file = summary_triples_file.parent / "entity_bank.json"
    relation_bank_file = summary_triples_file.parent / "relation_bank.json"
    
    entity_bank = {}
    if entity_bank_file.exists():
        with entity_bank_file.open("r", encoding="utf-8") as f:
            entity_bank = json.load(f)
    
    relation_bank = {}
    if relation_bank_file.exists():
        with relation_bank_file.open("r", encoding="utf-8") as f:
            relation_bank = json.load(f)
    
    total_triples = sum(len(e.get("triples", [])) for e in events_payload)
    print(f"✓ Loaded summary triples: {len(events_payload)} events, {total_triples} triples")
    print(f"  Entity bank: {len(entity_bank)}, relation bank: {len(relation_bank)}")
    
    return events_payload, entity_bank, relation_bank


def mark_key_entities(triples: List[Dict[str, Any]], key_entities_normalized: Set[str]) -> List[Dict[str, Any]]:
    """
    Mark which entities in the triples are key entities.
    Adds fields: is_key_entity_subject, is_key_entity_object
    """
    for triple in triples:
        subject_norm = normalize_for_match(triple.get("subject", ""))
        object_norm = normalize_for_match(triple.get("object", ""))
        
        triple["is_key_entity_subject"] = subject_norm in key_entities_normalized
        triple["is_key_entity_object"] = object_norm in key_entities_normalized
    
    return triples


def is_key_entity_triple(triple: Dict[str, Any], key_entities_normalized: Set[str]) -> bool:
    """Check whether a triple contains a key entity."""
    subject_norm = normalize_for_match(triple.get("subject", ""))
    object_norm = normalize_for_match(triple.get("object", ""))
    
    return subject_norm in key_entities_normalized or object_norm in key_entities_normalized


def sentence_split(text: str) -> List[str]:
    """Split into sentences."""
    pieces = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in pieces if p.strip()]


def build_windows(sentences: List[str], window_size: int, stride: int) -> List[str]:
    """Build sliding windows."""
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
    """Split into paragraphs (by the "1. ..." structure)."""
    parts = re.split(r"(?=\d+\.\s)", text.strip())
    cleaned = [p.strip() for p in parts if p.strip()]
    return cleaned


def extract_triples(text: str, 
                    prompt_template: str,
                    level: str,
                    key_entities: List[str],
                    event_meta: Dict[str, Any],
                    chunk_id: str,
                    model, 
                    tokenizer, 
                    max_new_tokens: int,
                    max_retries: int = 3,
                    debug_dir: Path = None) -> List[Dict[str, Any]]:
    """Extract triples (generic function; saves logs on failure)."""
    # Format the key entity list
    key_entities_text = "\n".join(f"- {e}" for e in key_entities)
    
    base_prompt = prompt_template.format(
        text=text,
        triple_format=TRIPLE_FORMAT_HINT,
        key_entities=key_entities_text,
        **event_meta,
    )
    
    error_history = []
    all_attempts = []
    data = None
    
    for attempt in range(max_retries):
        if attempt == 0:
            prompt = base_prompt
        else:
            print(f"\n  ⟳ Retry {attempt+1}/{max_retries} (chunk={chunk_id})")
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
2. Every triple has all required fields
3. Quotes inside strings use single quotes or are escaped
4. The output ends with }} and ]
"""
        
        try:
            raw = generate(model, tokenizer, prompt, max_new_tokens=max_new_tokens, enable_thinking=False)
            all_attempts.append(raw)
            data = extract_json_block(raw)
            if attempt > 0:
                print(f"  ✓ Retry succeeded (chunk={chunk_id})")
            break
        except (ValueError, json.JSONDecodeError) as e:
            error_history.append({
                "error": f"{type(e).__name__}: {str(e)}",
                "output": raw if 'raw' in locals() else "(no output)"
            })
            continue
    
    # All retries failed; save a log
    if data is None:
        if debug_dir:
            debug_dir.mkdir(parents=True, exist_ok=True)
            debug_file = debug_dir / f"failed_chunk_{event_meta['event_id']}_{chunk_id}.txt"
            with debug_file.open("w", encoding="utf-8") as f:
                for i, attempt_output in enumerate(all_attempts):
                    f.write(f"==== Attempt {i+1} ====\n")
                    f.write(attempt_output)
                    f.write("\n\n")
                    if i < len(error_history):
                        f.write(f"Error: {error_history[i]['error']}\n\n")
            print(f"\n  ⚠️  Skipping unparseable chunk (event={event_meta['event_id']}, chunk={chunk_id}, see {debug_file})")
        else:
            print(f"\n  ⚠️  Skipping unparseable chunk (event={event_meta['event_id']}, chunk={chunk_id})")
        return []
    
    # Handle both formats: dict {"triples": [...]} or a bare list [...]
    if isinstance(data, list):
        triples = data
    elif isinstance(data, dict):
        triples = data.get("triples", [])
    else:
        triples = []
    
    results = []
    
    for triple in triples:
        if not isinstance(triple, dict):
            continue
        
        # Ensure fields are strings (guard against the model returning ints or other types)
        subject = str(triple.get("subject", "")).strip()
        relation = str(triple.get("relation", "")).strip()
        obj = str(triple.get("object", "")).strip()
        # Ensure types are integers (JSON may return strings)
        try:
            subject_type = int(triple.get("subject_type", 0))
        except (ValueError, TypeError):
            subject_type = 0
        try:
            object_type = int(triple.get("object_type", 0))
        except (ValueError, TypeError):
            object_type = 0
        
        if not (subject and relation and obj):
            continue
        
        # Validate the type range
        if not (1 <= subject_type <= 7):
            subject_type = 1
        if not (1 <= object_type <= 7):
            object_type = 1
        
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


def chunk_list(items: List[str], size: int):
    """Split a list into chunks."""
    for idx in range(0, len(items), size):
        yield items[idx: idx + size]


def unique_preserve_order(items: List[str]) -> List[str]:
    """Deduplicate while preserving order."""
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def intra_event_disambiguate(mentions: List[str],
                              model,
                              tokenizer,
                              kind: str,
                              max_new_tokens: int,
                              batch_size: int = 8,
                              global_bank: Dict[str, Dict[str, Any]] = None,
                              disamb_cache: Dict[str, str] = None,
                              debug_dir: str = None) -> Dict[str, str]:
    """
    Stage 1: intra-event disambiguation - entities within the same event are disambiguated against each other
    
    Procedure:
    1. First check the cache and the global bank (if provided) - quickly filter out known entities
    2. Run intra-event disambiguation on unmatched mentions - in batches
    3. Check the disambiguation results and reject obviously wrong merges - post-check
    
    Example: ["Messi", "Leo Messi", "Lionel Messi"] -> unified as "Lionel Messi"
    """
    normalized = [normalize_string(m) for m in mentions if normalize_string(m)]
    normalized = unique_preserve_order(normalized)
    if len(normalized) <= 1:
        return {m: m for m in normalized}
    
    mapping: Dict[str, str] = {}
    local_bank: Dict[str, List[str]] = {}  # temporary intra-event entity bank
    
    # ========== Step 1: check the cache and the global bank ==========
    unmatched_mentions = []
    if disamb_cache or global_bank:
        # Build the normalized mapping of the global bank
        bank_normalized_to_original = {}
        if global_bank:
            bank_normalized_to_original = {normalize_for_match(k): k for k in global_bank.keys()}
        
        for mention in normalized:
            matched = False
            
            # 1.1 Check the cache
            if disamb_cache and mention in disamb_cache:
                canonical = disamb_cache[mention]
                mapping[mention] = canonical
                # ⚠️ Not added to local_bank: it comes from the global side and should not appear in the intra-event prompt
                matched = True
            
            # 1.2 Check the global bank (exact match)
            elif global_bank:
                mention_normalized = normalize_for_match(mention)
                if mention_normalized in bank_normalized_to_original:
                    canonical = bank_normalized_to_original[mention_normalized]
                    mapping[mention] = canonical
                    # ⚠️ Not added to local_bank: it comes from the global side and should not appear in the intra-event prompt
                    if disamb_cache is not None:
                        disamb_cache[mention] = canonical
                    matched = True
            
            if not matched:
                unmatched_mentions.append(mention)
    else:
        unmatched_mentions = normalized.copy()
    
    # If all mentions are matched, return directly
    if not unmatched_mentions:
        return mapping
    
    # ========== Step 2: intra-event disambiguation of unmatched mentions ==========
    for chunk in chunk_list(unmatched_mentions, batch_size):
        # Reference the entities already disambiguated within this event
        existing_keys = list(local_bank.keys())
        existing_text = "\n".join(f"- {k}" for k in existing_keys) or "  (none)"
        mentions_text = "\n".join(f"- {m}" for m in chunk)
        
        prompt = f"""You are disambiguating {kind}s within a SINGLE event.

Existing {kind}s (already disambiguated in this event):
{existing_text}

New mentions (from the same event):
{mentions_text}

Task:
- For EACH new mention, decide if it EXACTLY matches an existing {kind} in THIS event.
- If multiple new mentions refer to the SAME EXACT ENTITY, group them under ONE canonical name.
- ONLY merge mentions that are OBVIOUSLY the same (synonyms, abbreviations, translations).
- If NOTHING needs disambiguation, return {{"results": []}}.

WHEN TO MERGE (conservative):
✓ Exact synonyms: "NYC" = "New York City"
✓ Same person with different name forms: "Messi" = "Lionel Messi" = "Leo Messi"
✓ Translations: "\u6885\u897f" = "Messi"
✓ Abbreviations: "USA" = "United States of America"
✓ Case differences: "john" = "John"

NEVER MERGE (strict rules):
✗ Individual → Collective: "Lionel Messi" ≠ "Players", "John Smith" ≠ "people"
✗ Specific → Generic: "goalkeeper" ≠ "player", "captain" ≠ "person"
✗ Proper Name → Common Noun: ANY multi-word capitalized name ≠ lowercase common noun
✗ Entity with Context → Base Entity: "Argentina's defense" ≠ "Argentina"
✗ Different individuals: "Mbappé" ≠ "Messi" (even if both are players)
✗ When uncertain: DO NOT MERGE

EXAMPLES OF CORRECT BEHAVIOR:
- Input: ["Kylian Mbappé", "Players"] → NO merge (individual ≠ collective)
- Input: ["Lionel Messi", "Players"] → NO merge (proper name ≠ generic term)
- Input: ["Messi", "\u6885\u897f", "Lionel Messi"] → Merge to "Lionel Messi"
- Input: ["France", "French team"] → NO merge (different specificity)

Answer ONLY with JSON:
{{
  "results": [
    {{"mention": "...", "match": true, "canonical": "..."}},
    ...
  ]
}}
"""
        
        # 🔍 Debug: save the input before calling
        debug_file = None
        if debug_dir:
            debug_file = os.path.join(debug_dir, f"intra_disamb_{kind}_{int(time.time()*1000000)}.json")
            debug_data = {
                "timestamp": datetime.now().isoformat(),
                "kind": kind,
                "chunk": chunk,
                "chunk_size": len(chunk),
                "existing_keys": existing_keys,
                "prompt": prompt,
                "status": "calling_llm"
            }
            os.makedirs(debug_dir, exist_ok=True)
            with open(debug_file, "w", encoding="utf-8") as f:
                json.dump(debug_data, f, ensure_ascii=False, indent=2)
        
        try:
            raw = generate(model, tokenizer, prompt, max_new_tokens=max_new_tokens, 
                          temperature=0.0, enable_thinking=False)
            data = extract_json_block(raw)
            if isinstance(data, dict):
                results = data.get("results", [])
            else:
                results = []
        
            # 🔍 Debug: update the output
            if debug_file:
                debug_data["raw_output"] = raw
                debug_data["parsed_results"] = results
                debug_data["results_count"] = len(results)
                debug_data["success"] = True
                debug_data["status"] = "completed"
                with open(debug_file, "w", encoding="utf-8") as f:
                    json.dump(debug_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            results = []
            # 🔍 Debug: save the error
            if debug_file:
                debug_data["error"] = str(e)
                debug_data["error_type"] = type(e).__name__
                debug_data["success"] = False
                debug_data["status"] = "error"
                with open(debug_file, "w", encoding="utf-8") as f:
                    json.dump(debug_data, f, ensure_ascii=False, indent=2)
        
        # ========== Step 3: use the LLM to check whether the disambiguation results are reasonable ==========
        # Collect all merge decisions in this batch
        merge_decisions = []
        for res in results:
            if res.get("match") is True:
                mention = normalize_string(res.get("mention", ""))
                canonical = normalize_string(res.get("canonical") or mention)
                if mention and canonical and mention != canonical:
                    merge_decisions.append((mention, canonical))
        
        # If there are merge decisions, check them with the LLM
        validated_merges = set()
        if merge_decisions:
            print(f" 🔍checking {len(merge_decisions)} merges...", end="", flush=True)
            decisions_text = "\n".join([f"- \"{m}\" → \"{c}\"" for m, c in merge_decisions])
            
            check_prompt = f"""You are checking if entity disambiguation decisions are correct.

The following {kind} merges were proposed:
{decisions_text}

Task: For EACH merge, determine if it's CORRECT or WRONG.

A merge is CORRECT if:
✓ Same entity with different forms: "Messi" → "Lionel Messi" ✓
✓ Translation: "\u6885\u897f" → "Messi" ✓
✓ Abbreviation: "NYC" → "New York City" ✓

A merge is WRONG if:
✗ Individual → Collective: "Lionel Messi" → "Players" ✗
✗ Proper name → Generic term: "Kylian Mbappé" → "players" ✗
✗ Different entities: "Mbappé" → "Messi" ✗
✗ Person name → Team/Group: "John" → "team" ✗

Answer ONLY with JSON:
{{
  "checks": [
    {{"mention": "...", "canonical": "...", "correct": true/false}},
    ...
  ]
}}
"""
            
            try:
                check_raw = generate(model, tokenizer, check_prompt, max_new_tokens=max_new_tokens,
                                    temperature=0.0, enable_thinking=False)
                check_data = extract_json_block(check_raw)
                checks = check_data.get("checks", [])
                
                for check in checks:
                    if check.get("correct") is True:
                        mention = normalize_string(check.get("mention", ""))
                        canonical = normalize_string(check.get("canonical", ""))
                        validated_merges.add((mention, canonical))
            except Exception as e:
                # On check failure, be conservative: reject all merges
                validated_merges = set()
            
            # Print the check result
            rejected_count = len(merge_decisions) - len(validated_merges)
            if rejected_count > 0:
                print(f" ⚠️rejected {rejected_count}", flush=True)
            else:
                print(f" ✓all passed", flush=True)
        
        # Apply the validated results
        for res in results:
            if res.get("match") is not True:
                continue
            
            mention = normalize_string(res.get("mention", ""))
            canonical = normalize_string(res.get("canonical") or mention)
            
            if not mention or not canonical:
                continue
            
            # Check whether it passed validation
            if mention != canonical and (mention, canonical) not in validated_merges:
                # Failed validation; keep it separate
                mapping[mention] = mention
                local_bank[mention] = [mention]
                if disamb_cache is not None:
                    disamb_cache[mention] = mention
                continue
            
            # Passed validation; accept the merge
            mapping[mention] = canonical
            if canonical not in local_bank:
                local_bank[canonical] = []
            if mention not in local_bank[canonical]:
                local_bank[canonical].append(mention)
        
            # ✅ Update the cache immediately
            if disamb_cache is not None:
                disamb_cache[mention] = canonical
            
            # ✅ Update the global bank immediately (structure only, frequencies not accumulated)
            if global_bank is not None:
                canonical_normalized = normalize_for_match(canonical)
                # Find the global group for this canonical
                matched_global_canonical = None
                for gk in global_bank.keys():
                    if normalize_for_match(gk) == canonical_normalized:
                        matched_global_canonical = gk
                        break
                
                if matched_global_canonical:
                    # Update the existing group (only ensure the mention exists; frequencies not accumulated)
                    mentions_dict = global_bank[matched_global_canonical].get("mentions", {})
                    if not isinstance(mentions_dict, dict):
                        mentions_dict = {m: 1 for m in mentions_dict}
                    if mention not in mentions_dict:
                        mentions_dict[mention] = 0  # placeholder; frequencies are counted in batch later
                    global_bank[matched_global_canonical]["mentions"] = mentions_dict
                else:
                    # Create a new group (placeholder)
                    global_bank[canonical] = {"mentions": {mention: 0}}
        
        # Ensure every mention in the chunk has a mapping
        for mention in chunk:
            if mention not in mapping:
                mapping[mention] = mention
                if mention not in local_bank:
                    local_bank[mention] = [mention]
                if disamb_cache is not None:
                    disamb_cache[mention] = mention
    
    return mapping



def batch_disambiguate(mentions: List[str],
                       bank: Dict[str, Dict[str, Any]],
                       kind: str,
                       model,
                       tokenizer,
                       max_new_tokens: int,
                       batch_size: int = 30,
                       max_refs: int = 150,
                       disamb_cache: Dict[str, str] = None,
                       debug_dir: str = None) -> tuple[Dict[str, str], set[str], Dict[str, tuple[str, str]]]:
    """
    Two-stage disambiguation strategy (optimized):
    
    Stage 1: intra-event disambiguation - entities within the event are first disambiguated against each other
    Stage 2: global comparison - cache + exact matching + LLM disambiguation (on demand)
    
    Optimizations:
    - Caching: avoid re-disambiguating the same mention
    - Exact-match pre-check: mentions that match directly skip the LLM
    - Larger batches: fewer LLM calls
    - Keep original frequencies: counted before deduplication so canonical selection reflects true frequencies
    
    Returns:
        (final_mapping, modified_groups, wrong_disambiguations): 
        - final_mapping: mention -> canonical mapping
        - modified_groups: set of canonicals of the groups modified in this call
        - wrong_disambiguations: wrong disambiguation records {mention: (wrong_canonical, reason)}
    """
    # 📊 Step 1: count original frequencies (before deduplication)
    from collections import Counter
    original_mentions = [normalize_string(m) for m in mentions if normalize_string(m)]
    mention_freq_counter = Counter(original_mentions)  # keep original frequencies
    
    # Step 2: deduplicate (for LLM disambiguation, fewer calls)
    normalized = unique_preserve_order(original_mentions)
    if not normalized:
        return {}, set(), {}  # return three items: mapping, modified_groups, wrong_disambiguations
    
    # Initialize caches
    if disamb_cache is None:
        disamb_cache = {}
    
    # Collect all wrong disambiguation decisions
    all_wrong_disambiguations = {}  # {mention: (wrong_canonical, reason)}
    
    # Stage 1: intra-event disambiguation
    print(f"      [Stage 1] Intra-event disambiguation: {len(normalized)} {kind}(s).", end=" ", flush=True)
    intra_map = intra_event_disambiguate(
        normalized, 
        model, 
        tokenizer, 
        kind, 
        max_new_tokens, 
        batch_size=8,
        global_bank=bank,
        disamb_cache=disamb_cache,
        debug_dir=debug_dir
    )
    unique_after_intra = unique_preserve_order(intra_map.values())  # order-preserving dedup
    print(f"→ {len(unique_after_intra)} unique", flush=True)
    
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
        # Build the normalized mapping (for exact matching)
        bank_normalized_to_original = {normalize_for_match(k): k for k in bank.keys()}
        
        # Global comparison (cache + exact matching + LLM disambiguation)
        global_mapping: Dict[str, str] = {}
        need_llm_disambig = []  # entities that need LLM disambiguation
        
        # Pre-check: cache lookup + exact matching (avoid repeated disambiguation)
        for mention in unique_after_intra:
            # 1. Check the cache
            if mention in disamb_cache:
                cached_canonical = disamb_cache[mention]
                # 🔍 Find the current bank group via its mentions
                # mention and cached_canonical should both be in the same group
                found_in_cache = False
                for bank_canonical, bank_data in bank.items():
                    bank_mentions = bank_data.get("mentions", {})
                    if not isinstance(bank_mentions, dict):
                        bank_mentions = {m: 1 for m in bank_mentions}
                    # Check whether mention or cached_canonical is in this group (they should be in the same group)
                    if (mention in bank_mentions or 
                        cached_canonical in bank_mentions or 
                        normalize_for_match(cached_canonical) == normalize_for_match(bank_canonical)):
                        global_mapping[mention] = bank_canonical
                        disamb_cache[mention] = bank_canonical  # update cache to the latest canonical
                        found_in_cache = True
                        break
                if found_in_cache:
                    continue
            
            # 2. Exact match
            mention_normalized = normalize_for_match(mention)
            if mention_normalized in bank_normalized_to_original:
                # Exact match; use the canonical name from the bank directly
                matched_canonical = bank_normalized_to_original[mention_normalized]
                global_mapping[mention] = matched_canonical
                disamb_cache[mention] = matched_canonical  # update cache
            else:
                # Needs LLM disambiguation
                need_llm_disambig.append(mention)
        
        exact_match_count = len(unique_after_intra) - len(need_llm_disambig)
        print(f"      [Stage 2] Global comparison: {len(unique_after_intra)} unique entities vs {len(bank)} global entities")
        print(f"        ├─ Cache hits + exact matches: {exact_match_count} (LLM skipped)")
        print(f"        └─ Need LLM disambiguation: {len(need_llm_disambig)}")
        
        mention_batch_size = 15  # batch size (kept small for better disambiguation quality)
        
        if not need_llm_disambig:
            print(f"        ✓ All matched; no LLM needed")
        else:
            existing_keys = list(bank.keys())
        
        # Only process entities that need LLM disambiguation
        for mention_batch_idx, mention_chunk in enumerate(chunk_list(need_llm_disambig, mention_batch_size)):
            # Track which mentions have not been matched yet
            unmatched_mentions = set(mention_chunk)
            
            # Reference global entities in batches (to avoid overly long prompts)
            for ref_chunk_idx, ref_chunk in enumerate(chunk_list(existing_keys, max_refs)):
                if not unmatched_mentions:
                    # All mentions matched; exit early
                    break
                
                existing_text = "\n".join(f"- {k}" for k in ref_chunk)
                mentions_text = "\n".join(f"- {m}" for m in unmatched_mentions)
                
                prompt = DISAMB_PROMPT.format(
                    kind=kind,
                    existing=existing_text,
                    mentions=mentions_text,
                )
                
                # 🔍 Debug: save the input before calling
                debug_file = None
                if debug_dir:
                    debug_file = os.path.join(debug_dir, f"disamb_{kind}_{mention_batch_idx}_{ref_chunk_idx}_{int(time.time()*1000)}.json")
                    debug_data = {
                        "timestamp": datetime.now().isoformat(),
                        "kind": kind,
                        "mentions": list(unmatched_mentions),
                        "mentions_count": len(unmatched_mentions),
                        "existing": ref_chunk,
                        "existing_count": len(ref_chunk),
                        "prompt": prompt,
                        "status": "calling_llm"
                    }
                    os.makedirs(debug_dir, exist_ok=True)
                    with open(debug_file, "w", encoding="utf-8") as f:
                        json.dump(debug_data, f, ensure_ascii=False, indent=2)
                
                try:
                    raw = generate(model, tokenizer, prompt, max_new_tokens=max_new_tokens,
                                  temperature=0.0, enable_thinking=False)
                    data = extract_json_block(raw)
                    # The disambiguation prompt asks for a dict, but handle a list just in case
                    if isinstance(data, dict):
                        results = data.get("results", [])
                    else:
                        results = []
                    
                    # 🔍 Debug: update the output
                    if debug_file:
                        debug_data["raw_output"] = raw
                        debug_data["parsed_results"] = results
                        debug_data["results_count"] = len(results)
                        debug_data["success"] = True
                        debug_data["status"] = "completed"
                        with open(debug_file, "w", encoding="utf-8") as f:
                            json.dump(debug_data, f, ensure_ascii=False, indent=2)
                except Exception as e:
                    results = []
                    # 🔍 Debug: save the error
                    if debug_file:
                        debug_data["error"] = str(e)
                        debug_data["error_type"] = type(e).__name__
                        debug_data["success"] = False
                        debug_data["status"] = "error"
                        with open(debug_file, "w", encoding="utf-8") as f:
                            json.dump(debug_data, f, ensure_ascii=False, indent=2)
                
                # ========== LLM validation: check whether the global disambiguation results are reasonable ==========
                # Collect all merge decisions in this batch
                merge_decisions = []
                for res in results:
                    if res.get("match") is True:
                        mention = normalize_string(res.get("mention", ""))
                        canonical = normalize_string(res.get("canonical") or mention)
                        canonical_normalized = normalize_for_match(canonical)
                        if canonical_normalized in bank_normalized_to_original:
                            matched_canonical = bank_normalized_to_original[canonical_normalized]
                            if mention and matched_canonical and mention != matched_canonical:
                                merge_decisions.append((mention, matched_canonical))
                
                # If there are merge decisions, check them with the LLM and record wrong disambiguations
                validated_merges = set()
                wrong_disambiguations = {}  # {mention: (wrong_canonical, reason)}
                
                # Build mention -> matched_canonical mapping (to look up the real canonical)
                mention_to_matched_canonical = {m: c for m, c in merge_decisions}
                
                if merge_decisions:
                    print(f"[checking {len(merge_decisions)}]", end="", flush=True)
                    decisions_text = "\n".join([f"- \"{m}\" → \"{c}\"" for m, c in merge_decisions])
                    
                    check_prompt = f"""You are checking if {kind} disambiguation decisions are correct.

The following {kind} merges were proposed:
{decisions_text}

Task: For EACH merge, determine if it's CORRECT or WRONG.

A merge is CORRECT if:
✓ Same entity with different forms: "Messi" → "Lionel Messi" ✓
✓ Translation: "\u6885\u897f" → "Messi" ✓
✓ Abbreviation: "NYC" → "New York City" ✓

A merge is WRONG if:
✗ Individual → Collective: "Lionel Messi" → "Players" ✗
✗ Proper name → Generic term: "Kylian Mbappé" → "players" ✗
✗ Different entities: "Mbappé" → "Messi" ✗
✗ Person name → Team/Group: "John" → "team" ✗

Answer ONLY with JSON:
{{
  "checks": [
    {{"mention": "...", "canonical": "...", "correct": true/false, "reason": "..."}},
    ...
  ]
}}
"""
                
                try:
                    check_raw = generate(model, tokenizer, check_prompt, max_new_tokens=max_new_tokens,
                                  temperature=0.0, enable_thinking=False)
                    check_data = extract_json_block(check_raw)
                    checks = check_data.get("checks", [])
                    
                    for check in checks:
                        mention = normalize_string(check.get("mention", ""))
                        check_canonical = normalize_string(check.get("canonical", ""))
                        is_correct = check.get("correct")
                        
                        # Get the real matched_canonical from merge_decisions
                        matched_canonical = mention_to_matched_canonical.get(mention)
                        if not matched_canonical:
                            continue
                        
                        if is_correct is True:
                            validated_merges.add((mention, matched_canonical))
                        elif is_correct is False:
                            # Record the wrong disambiguation (using the real matched_canonical)
                            reason = check.get("reason", "failed validation")
                            wrong_disambiguations[mention] = (matched_canonical, reason)
                            all_wrong_disambiguations[mention] = (matched_canonical, reason)  # collect globally
                    
                    # Print the check result
                    error_count = len(wrong_disambiguations)
                    if error_count > 0:
                        print(f"[❌{error_count} wrong]", end="", flush=True)
                    else:
                        print(f"[✓]", end="", flush=True)
                except Exception as e:
                    # On check failure, be conservative: reject all merges
                    validated_merges = set()
                    print(f"[check failed]", end="", flush=True)
                
                # Process the matches returned by the model (after validation)
                for res in results:
                    mention_norm = normalize_string(res.get("mention", ""))
                    if mention_norm not in unmatched_mentions:
                        continue
                    
                    is_match = res.get("match", False)
                    canonical_raw = res.get("canonical", "")
                    
                    # If matched, verify the canonical is in the bank
                    if is_match and canonical_raw:
                        canonical_norm = normalize_string(canonical_raw)
                        canonical_normalized = normalize_for_match(canonical_norm)
                        
                        # Look up in the bank (normalized match)
                        if canonical_normalized in bank_normalized_to_original:
                            actual_canonical = bank_normalized_to_original[canonical_normalized]
                            global_mapping[mention_norm] = actual_canonical
                            disamb_cache[mention_norm] = actual_canonical  # update cache
                            unmatched_mentions.remove(mention_norm)
                            
                            # ✅ Update the global bank immediately (structure only, frequencies not accumulated)
                            if actual_canonical in bank:
                                mentions_dict = bank[actual_canonical].get("mentions", {})
                                if not isinstance(mentions_dict, dict):
                                    mentions_dict = {m: 1 for m in mentions_dict}
                                if mention_norm not in mentions_dict:
                                    mentions_dict[mention_norm] = 0  # placeholder; frequencies are counted in batch later
                                bank[actual_canonical]["mentions"] = mentions_dict
            
            # Mentions still unmatched map to themselves
            for mention in unmatched_mentions:
                global_mapping[mention] = mention
                disamb_cache[mention] = mention  # cache new entity
                
                # ✅ Create the new group in the global bank immediately (placeholder)
                if mention not in bank:
                    bank[mention] = {"mentions": {mention: 0}}  # frequencies counted in batch later
            
            print(f".", end="", flush=True)
        
        print(f" LLM processing done", end="")
    
    # ========== Merge the two stage mappings ==========
    # original mention -> intra-event canonical -> global canonical
    final_mapping: Dict[str, str] = {}
    
    # Rebuild the normalized mapping (for deduplication checks)
    bank_normalized_to_original_updated = {normalize_for_match(k): k for k in bank.keys()}
    
    # 🔧 Step 1: collect the group membership and frequency of every mention (using original frequencies)
    mention_counts: Dict[str, Dict[str, int]] = {}  # {normalized_group: {mention: count}}
    
    # Iterate over original mentions (with frequencies), not the deduplicated normalized list
    for original_mention, freq in mention_freq_counter.items():
        intra_canonical = intra_map.get(original_mention, original_mention)
        global_canonical = global_mapping.get(intra_canonical, intra_canonical)
        
        # Find the normalized group this mention belongs to
        canonical_normalized = normalize_for_match(global_canonical)
        if canonical_normalized in bank_normalized_to_original_updated:
            # Belongs to an existing group
            group_key = canonical_normalized
        else:
            # New group
            group_key = canonical_normalized
        
        # Count frequencies (using original frequencies)
        if group_key not in mention_counts:
            mention_counts[group_key] = {}
        mention_counts[group_key][original_mention] = mention_counts[group_key].get(original_mention, 0) + freq
    
    # 🔧 Step 2: update the bank and dynamically pick the most frequent mention as the canonical name
    modified_groups = set()  # track groups modified in this call
    
    for group_normalized, mentions_freq in mention_counts.items():
        if group_normalized in bank_normalized_to_original_updated:
            # Existing group: merge frequencies
            old_canonical = bank_normalized_to_original_updated[group_normalized]
            
            # Get historical frequencies from the bank (if the bank structure is a dict)
            if isinstance(bank[old_canonical]["mentions"], dict):
                # New format: already a frequency dict
                for mention, count in mentions_freq.items():
                    bank[old_canonical]["mentions"][mention] = bank[old_canonical]["mentions"].get(mention, 0) + count
            else:
                # Old format: needs conversion (backward compatibility)
                old_mentions_list = bank[old_canonical]["mentions"]
                new_freq_dict = {m: 1 for m in old_mentions_list}
                for mention, count in mentions_freq.items():
                    new_freq_dict[mention] = new_freq_dict.get(mention, 0) + count
                bank[old_canonical]["mentions"] = new_freq_dict
            
            # 🎯 Pick the most frequent mention as the new canonical name
            all_mentions_freq = bank[old_canonical]["mentions"]
            
            # Ensure old_canonical is in mentions (for later mapping)
            # Note: use a small frequency (1) so it does not affect canonical selection
            # old_canonical may never have appeared as an original mention and should not get a fake high frequency
            if old_canonical not in all_mentions_freq:
                all_mentions_freq[old_canonical] = 1
            
            most_common_mention = max(all_mentions_freq.items(), key=lambda x: x[1])[0]
            
            # If the most frequent mention is not the current key, reorganize the bank
            if most_common_mention != old_canonical:
                # Delete the old key and add the new key
                bank[most_common_mention] = bank.pop(old_canonical)
                # Update the mapping
                bank_normalized_to_original_updated[group_normalized] = most_common_mention
            
            # Record the modified group
            modified_groups.add(most_common_mention)
            
            # Map all mentions to the current best canonical name
            for mention in mentions_freq.keys():
                final_mapping[mention] = most_common_mention
        else:
            # New group: pick the most frequent mention as the canonical name
            most_common_mention = max(mentions_freq.items(), key=lambda x: x[1])[0]
            bank[most_common_mention] = {"mentions": mentions_freq.copy()}
            bank_normalized_to_original_updated[group_normalized] = most_common_mention
            
            # Record the newly added group
            modified_groups.add(most_common_mention)
            
            for mention in mentions_freq.keys():
                final_mapping[mention] = most_common_mention
    
    return final_mapping, modified_groups, all_wrong_disambiguations


def retry_wrong_disambiguations(wrong_disamb: Dict[str, tuple[str, str]],
                                 bank: Dict[str, Dict[str, Any]],
                                 kind: str,
                                 model,
                                 tokenizer,
                                 max_new_tokens: int,
                                 max_retries: int = 5,
                                 retry_batch_size: int = 5,
                                 disamb_cache: Dict[str, str] = None,
                                 debug_dir: str = None) -> Dict[str, str]:
    """
    Retry wrong disambiguations in batches (with error context).
    
    Args:
        wrong_disamb: {mention: (wrong_canonical, reason)} - wrong disambiguation records
        bank: global bank
        kind: "entity" or "relation"
        model, tokenizer: LLM model
        max_new_tokens: maximum number of generated tokens
        max_retries: maximum number of retry rounds (default 5)
        retry_batch_size: number of mentions per retry batch (default 5)
        disamb_cache: disambiguation cache
        debug_dir: debug log directory
    
    Returns:
        corrected_mapping: {mention: canonical} - corrected mapping
    """
    if not wrong_disamb:
        return {}
    
    if disamb_cache is None:
        disamb_cache = {}
    
    print(f"\n  🔄 Starting batch retry of wrong disambiguations ({len(wrong_disamb)} {kind}(s), up to {max_retries} rounds)...", flush=True)
    
    corrected_mapping = {}
    remaining_errors = dict(wrong_disamb)  # make a copy
    
    # Build the normalized mapping of the bank
    bank_normalized_to_original = {normalize_for_match(k): k for k in bank.keys()}
    bank_examples = list(bank.keys())[:100]  # take the first 100 as references
    
    for retry_round in range(1, max_retries + 1):
        if not remaining_errors:
            print(f"  ✅ All errors fixed before round {retry_round}!", flush=True)
            break
        
        print(f"  🔄 Retry round {retry_round} ({len(remaining_errors)} to fix)...", end="", flush=True)
        
        current_round_errors = {}
        mentions_to_retry = list(remaining_errors.keys())
        
        num_errors_before = len(remaining_errors)
        
        # Process in batches
        for batch_start in range(0, len(mentions_to_retry), retry_batch_size):
            batch_mentions = mentions_to_retry[batch_start:batch_start + retry_batch_size]
            
            # Build the batch retry prompt (with error context)
            mentions_with_errors = []
            for mention in batch_mentions:
                wrong_canonical, reason = remaining_errors[mention]
                mentions_with_errors.append({
                    "mention": mention,
                    "previous_wrong": wrong_canonical,
                    "reason": reason
                })
            
            errors_text = "\n".join([
                f"- \"{m['mention']}\" was wrongly mapped to \"{m['previous_wrong']}\" (reason: {m['reason']})"
                for m in mentions_with_errors
            ])
            
            mentions_text = "\n".join([f"- \"{m['mention']}\"" for m in mentions_with_errors])
            
            retry_prompt = f"""You are correcting previous wrong {kind} disambiguation decisions.

PREVIOUS WRONG DECISIONS:
{errors_text}

TASK: Re-disambiguate the following {kind} mentions correctly.

{kind.upper()} MENTIONS TO CORRECT:
{mentions_text}

EXISTING {kind.upper()} GROUPS (examples):
{', '.join([f'"{e}"' for e in bank_examples[:50]])}

CRITICAL RULES - WHEN TO MERGE:
✓ Same {kind} with different forms (e.g., "Messi" and "Lionel Messi")
✓ Translations (e.g., "\u6885\u897f" and "Messi")
✓ Abbreviations (e.g., "NYC" and "New York City")

CRITICAL RULES - NEVER MERGE:
✗ Individual person → Collective term (e.g., "Messi" → "Players")
✗ Proper name → Generic term (e.g., "Kylian Mbappé" → "players")
✗ Different entities (e.g., "Mbappé" → "Messi")
✗ Person name → Team/Group (e.g., "John" → "team")

For EACH mention, decide if it matches an existing group or should be a new group.

Answer ONLY with JSON:
{{
  "results": [
    {{"mention": "...", "match": true/false, "canonical": "..."}},
    ...
  ]
}}
"""
            
            try:
                raw_output = generate(model, tokenizer, retry_prompt, max_new_tokens=max_new_tokens,
                                     temperature=0.0, enable_thinking=False)
                
                # Save debug log
                if debug_dir:
                    debug_file = os.path.join(debug_dir, f"retry_{kind}_{retry_round}_{batch_start}_{int(time.time()*1000)}.json")
                    with open(debug_file, 'w', encoding='utf-8') as f:
                        json.dump({
                            "round": retry_round,
                            "batch_start": batch_start,
                            "prompt": retry_prompt,
                            "raw_output": raw_output,
                            "mentions": batch_mentions
                        }, f, ensure_ascii=False, indent=2)
                
                data = extract_json_block(raw_output)
                results = data.get("results", [])
                
                # ========== Batch-validate the retry results ==========
                merge_decisions = []
                for res in results:
                    if res.get("match") is True:
                        mention = normalize_string(res.get("mention", ""))
                        canonical = normalize_string(res.get("canonical") or mention)
                        canonical_normalized = normalize_for_match(canonical)
                        if canonical_normalized in bank_normalized_to_original:
                            matched_canonical = bank_normalized_to_original[canonical_normalized]
                            if mention and matched_canonical and mention != matched_canonical:
                                merge_decisions.append((mention, matched_canonical))
                
                validated_merges = set()
                new_errors = {}
                
                if merge_decisions:
                    print(f"[validating {len(merge_decisions)}]", end="", flush=True)
                    decisions_text = "\n".join([f"- \"{m}\" → \"{c}\"" for m, c in merge_decisions])
                    
                    check_prompt = f"""You are checking if corrected {kind} disambiguation decisions are correct.

The following {kind} merges were proposed (after correction):
{decisions_text}

Task: For EACH merge, determine if it's CORRECT or still WRONG.

A merge is CORRECT if:
✓ Same entity with different forms: "Messi" → "Lionel Messi" ✓
✓ Translation: "\u6885\u897f" → "Messi" ✓
✓ Abbreviation: "NYC" → "New York City" ✓

A merge is WRONG if:
✗ Individual → Collective: "Lionel Messi" → "Players" ✗
✗ Proper name → Generic term: "Kylian Mbappé" → "players" ✗
✗ Different entities: "Mbappé" → "Messi" ✗
✗ Person name → Team/Group: "John" → "team" ✗

Answer ONLY with JSON:
{{
  "checks": [
    {{"mention": "...", "canonical": "...", "correct": true/false, "reason": "..."}},
    ...
  ]
}}
"""
                    
                    try:
                        check_raw = generate(model, tokenizer, check_prompt, max_new_tokens=max_new_tokens,
                                           temperature=0.0, enable_thinking=False)
                        check_data = extract_json_block(check_raw)
                        checks = check_data.get("checks", [])
                        
                        for check in checks:
                            mention = normalize_string(check.get("mention", ""))
                            canonical = normalize_string(check.get("canonical", ""))
                            is_correct = check.get("correct")
                            
                            if is_correct is True:
                                validated_merges.add((mention, canonical))
                            elif is_correct is False:
                                reason = check.get("reason", "still failed validation")
                                new_errors[mention] = (canonical, reason)
                        
                        # Print the check result
                        still_wrong = len(new_errors)
                        if still_wrong > 0:
                            print(f"[{still_wrong} still wrong]", end="", flush=True)
                        else:
                            print(f"[✓all correct]", end="", flush=True)
                    except Exception as e:
                        # Validation failed; be conservative: accept no merges
                        validated_merges = set()
                        print(f"[validation failed]", end="", flush=True)
                
                # Apply the validated results
                for res in results:
                    mention = normalize_string(res.get("mention", ""))
                    if mention in batch_mentions:
                        is_match = res.get("match", False)
                        canonical = normalize_string(res.get("canonical") or mention)
                        canonical_normalized = normalize_for_match(canonical)
                        
                        if is_match and canonical_normalized in bank_normalized_to_original:
                            matched_canonical = bank_normalized_to_original[canonical_normalized]
                            
                            # Check whether it passed validation
                            if mention != matched_canonical and (mention, matched_canonical) in validated_merges:
                                # Passed validation; correction succeeded
                                corrected_mapping[mention] = matched_canonical
                                disamb_cache[mention] = matched_canonical
                                if mention in remaining_errors:
                                    del remaining_errors[mention]
                            elif mention == matched_canonical:
                                # Corrected to itself (even if it was in the bank, the model thinks it should not merge into another group)
                                corrected_mapping[mention] = mention
                                disamb_cache[mention] = mention
                                if mention in remaining_errors:
                                    del remaining_errors[mention]
                            elif mention in new_errors:
                                # Still wrong
                                current_round_errors[mention] = new_errors[mention]
                        else:
                            # As a new group (unmatched)
                            corrected_mapping[mention] = mention
                            disamb_cache[mention] = mention
                            if mention in remaining_errors:
                                del remaining_errors[mention]
            
            except Exception as e:
                print(f"\n  ⚠️ Batch retry failed: {str(e)[:100]}", flush=True)
                # Failed mentions remain in remaining_errors
        
        # Update remaining_errors to the errors newly produced in this round
        if current_round_errors:
            remaining_errors.update(current_round_errors)
        
        num_fixed_this_round = num_errors_before - len(remaining_errors)
        print(f".... fixed {num_fixed_this_round} this round", flush=True)

    
    # Handle mentions that are still wrong at the end (as standalone groups)
    if remaining_errors:
        print(f"  ⚠️ {len(remaining_errors)} {kind}(s) still failed after {max_retries} retry rounds; kept as standalone groups", flush=True)
        for mention in remaining_errors:
            corrected_mapping[mention] = mention  # as a standalone group
            disamb_cache[mention] = mention
    
    return corrected_mapping




def individual_disambiguate_single(mention: str,
                                    bank: Dict[str, Dict[str, Any]],
                                    kind: str,
                                    model,
                                    tokenizer,
                                    max_new_tokens: int,
                                    max_refs: int = 150,
                                    disamb_cache: Dict[str, str] = None,
                                    debug_dir: str = None) -> str:
    """
    Disambiguate a single mention on its own (used for repair disambiguation in abnormal cases).
    
    Args:
        mention: the mention to disambiguate
        bank: global bank
        kind: "entity" or "relation"
        other arguments are the same as batch_disambiguate
    
    Returns:
        The canonical name after disambiguation
    """
    if not mention:
        return mention
    
    # Initialize caches
    if disamb_cache is None:
        disamb_cache = {}
    
    # Collect all wrong disambiguation decisions
    all_wrong_disambiguations = {}  # {mention: (wrong_canonical, reason)}
    
    print(f"      🔧 Single disambiguation: '{mention}'", end=" ")
    
    # Build the normalized mapping
    bank_normalized_to_original = {normalize_for_match(k): k for k in bank.keys()}
    mention_normalized = normalize_for_match(mention)
    
    # 1. Exact-match check
    if mention_normalized in bank_normalized_to_original:
        matched_canonical = bank_normalized_to_original[mention_normalized]
        print(f"→ exact match: '{matched_canonical}'")
        disamb_cache[mention] = matched_canonical
        return matched_canonical
    
    # 2. LLM disambiguation (one mention at a time, compared against all global entities)
    all_existing_keys = list(bank.keys())
    
    # Reference global entities in batches
    for ref_chunk_idx, ref_chunk in enumerate(chunk_list(all_existing_keys, max_refs)):
        existing_text = "\n".join(f"- {k}" for k in ref_chunk)
        
        prompt = DISAMB_PROMPT.format(
            kind=kind,
            existing=existing_text,
            mentions=f"- {mention}",
        )
        
        # 🔍 Debug: save the input before calling
        debug_file = None
        if debug_dir:
            # The mention may contain '/', '\', ':', spaces, etc. that would be treated as path separators / invalid characters
            # (e.g., relation = "looks shocked/surprised" makes open() treat "looks shocked/" as a
            #  subdirectory, raising FileNotFoundError and aborting the whole pipeline). Replace them all with '_'.
            _safe_mention = re.sub(r'[^A-Za-z0-9._-]+', '_', mention[:20]).strip('_') or 'x'
            debug_file = os.path.join(debug_dir, f"individual_disamb_{kind}_{_safe_mention}_{ref_chunk_idx}_{int(time.time()*1000)}.json")
            debug_data = {
                "timestamp": datetime.now().isoformat(),
                "kind": kind,
                "mention": mention,
                "existing": ref_chunk,
                "existing_count": len(ref_chunk),
                "prompt": prompt,
                "status": "calling_llm"
            }
            os.makedirs(debug_dir, exist_ok=True)
            with open(debug_file, "w", encoding="utf-8") as f:
                json.dump(debug_data, f, ensure_ascii=False, indent=2)
        
        try:
            raw = generate(model, tokenizer, prompt, max_new_tokens=max_new_tokens,
                          temperature=0.0, enable_thinking=False)
            data = extract_json_block(raw)
            results = data.get("results", [])
            
            # 🔍 Debug: update the output
            if debug_file:
                debug_data["raw_output"] = raw
                debug_data["parsed_results"] = results
                debug_data["results_count"] = len(results)
                debug_data["success"] = True
                debug_data["status"] = "completed"
                with open(debug_file, "w", encoding="utf-8") as f:
                    json.dump(debug_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            results = []
            # 🔍 Debug: save the error
            if debug_file:
                debug_data["error"] = str(e)
                debug_data["error_type"] = type(e).__name__
                debug_data["success"] = False
                debug_data["status"] = "error"
                with open(debug_file, "w", encoding="utf-8") as f:
                    json.dump(debug_data, f, ensure_ascii=False, indent=2)
        
        # Process the result
        for res in results:
            res_mention = normalize_string(res.get("mention", ""))
            if res_mention == mention:
                is_match = res.get("match", False)
                canonical = normalize_string(res.get("canonical") or mention)
                canonical_normalized = normalize_for_match(canonical)
                
                if is_match and canonical_normalized in bank_normalized_to_original:
                    # Match found
                    matched_canonical = bank_normalized_to_original[canonical_normalized]
                    print(f"→ match: '{matched_canonical}'")
                    disamb_cache[mention] = matched_canonical
                    return matched_canonical
    
    # No match found; treat as a new entity
    print(f"→ new entity")
    disamb_cache[mention] = mention
    return mention


def fix_over_merged_group(canonical: str,
                          mentions_freq: Dict[str, int],
                          bank: Dict[str, Dict[str, Any]],
                          kind: str,
                          model,
                          tokenizer,
                          max_new_tokens: int,
                          disamb_cache: Dict[str, str] = None,
                          debug_dir: str = None) -> Dict[str, str]:
    """
    Repair an over-merged group: disambiguate each mention individually.
    
    Args:
        canonical: canonical name of the problematic group
        mentions_freq: all mentions in the group and their frequencies
        bank: global bank
        kind: "entity" or "relation"
        other arguments are the same as batch_disambiguate
    
    Returns:
        Repaired mapping: {mention -> new_canonical}
    """
    print(f"  🔧 Repairing over-merged {kind} group '{canonical}' ({len(mentions_freq)} mentions)")
    
    # Temporarily remove the problematic group from the bank so it does not match itself
    temp_removed_group = bank.pop(canonical, None)
    
    # Disambiguate each mention individually
    fixed_mapping = {}
    for mention in mentions_freq.keys():
        new_canonical = individual_disambiguate_single(
            mention, bank, kind, model, tokenizer, max_new_tokens,
            disamb_cache=disamb_cache, debug_dir=debug_dir
        )
        fixed_mapping[mention] = new_canonical
    
    # Restore the original group (if some mentions really belong to it)
    if temp_removed_group:
        bank[canonical] = temp_removed_group
    
    # Reorganize mentions according to the repaired mapping
    new_groups: Dict[str, Dict[str, int]] = {}  # {new_canonical: {mention: freq}}
    for mention, freq in mentions_freq.items():
        new_canonical = fixed_mapping[mention]
        if new_canonical not in new_groups:
            new_groups[new_canonical] = {}
        new_groups[new_canonical][mention] = freq
    
    # Update the bank
    # 1. Remove the original problematic group
    bank.pop(canonical, None)
    
    # 2. Merge the repaired mentions into the correct groups
    for new_canonical, new_mentions_freq in new_groups.items():
        if new_canonical in bank:
            # Merge into an existing group
            existing_mentions = bank[new_canonical].get("mentions", {})
            if not isinstance(existing_mentions, dict):
                existing_mentions = {m: 1 for m in existing_mentions}
            
            for mention, freq in new_mentions_freq.items():
                existing_mentions[mention] = existing_mentions.get(mention, 0) + freq
            
            bank[new_canonical]["mentions"] = existing_mentions
            
            # Re-pick the most frequent mention as canonical
            most_common = max(existing_mentions.items(), key=lambda x: x[1])[0]
            if most_common != new_canonical:
                # Rename the group
                if most_common not in bank:
                    bank[most_common] = bank.pop(new_canonical)
                else:
                    print(f"    ⚠️  Rename conflict: '{new_canonical}' → '{most_common}', keeping the original name")
        else:
            # Create a new group
            bank[new_canonical] = {"mentions": new_mentions_freq.copy()}
    
    print(f"  ✓ Repair done: 1 original group → {len(new_groups)} groups")
    for new_canonical in list(new_groups.keys())[:5]:  # show only the first 5
        print(f"    - {new_canonical}: {len(new_groups[new_canonical])} mentions")
    
    return fixed_mapping


def extract_event_triples(event: Dict[str, Any],
                          key_entities: List[str],
                          key_entities_normalized: Set[str],
                          extract_model, 
                          extract_tokenizer,
                          window_size: int,
                          stride: int,
                          max_new_tokens: int,
                          debug_dir: Path = None,
                          progress_callback = None,
                          partial_result: Dict[str, Any] = None) -> Dict[str, Any]:
    """Extract triples for a single event (three levels, with resume support)."""
    event_meta = {
        "event_id": event["event_id"],
        "title": event["title"],
        "start": event["start"],
        "end": event["end"],
    }
    
    detailed_text = event.get("detailed_description", "")
    if not detailed_text:
        print(f"  ⚠️  Event {event['event_id']} has no detailed_description")
        return {
            "event_id": event["event_id"],
            "title": event["title"],
            "start": event["start"],
            "end": event["end"],
            "triples": [],
        }
    
    # Prepare the inputs for the three levels
    sentences = sentence_split(detailed_text)
    fine_chunks = build_windows(sentences, window_size, stride)
    paragraph_chunks = split_paragraphs(detailed_text)
    global_chunk = detailed_text.strip()
    
    # Resume from a partial result
    triples: List[Dict[str, Any]] = []
    start_fine_idx = 0
    start_para_idx = 0
    skip_fine = False
    skip_para = False
    skip_event = False
    
    if partial_result and isinstance(partial_result, dict):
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
            print(f"  ⟳ Resuming from checkpoint: fine-grained stage completed {start_fine_idx}/{len(fine_chunks)} windows")
        elif stage == "paragraph":
            skip_fine = True
            start_para_idx = partial_result.get("para_progress", 0)
            print(f"  ⟳ Resuming from checkpoint: paragraph level completed {start_para_idx}/{len(paragraph_chunks)} paragraphs")
        elif stage == "event":
            skip_fine = True
            skip_para = True
            print(f"  ⟳ Resuming from checkpoint: starting event-level extraction")
        elif stage == "completed":
            return {
                "event_id": event["event_id"],
                "title": event["title"],
                "start": event["start"],
                "end": event["end"],
                "triples": triples,
            }
    
    # 1. Fine-grained extraction
    if not skip_fine and len(fine_chunks) > 0:
        print(f"  → Fine-grained extraction: {len(fine_chunks)} windows")
        fine_start = time.time()
        for idx, chunk in enumerate(fine_chunks):
            if idx < start_fine_idx:
                continue
            chunk_id = f"fine_{idx:03d}"
            chunk_triples = extract_triples(
                chunk,
                FINE_PROMPT,
                "fine",
                key_entities,
                event_meta,
                chunk_id,
                extract_model,
                extract_tokenizer,
                max_new_tokens,
                debug_dir=debug_dir,
            )
            triples.extend(chunk_triples)
            
            # Save progress every 10 windows
            if progress_callback and (idx + 1) % 10 == 0:
                progress_callback({
                    "event_id": event["event_id"],
                    "stage": "fine_grained",
                    "fine_progress": idx + 1,
                    "triples": triples,
                })
                print(f"    💾 Progress saved ({idx+1}/{len(fine_chunks)})")
        
        fine_time = time.time() - fine_start
        print(f"    Fine-grained triples: +{len([t for t in triples if t.get('level')=='fine'])}, time: {fine_time:.1f}s")
    
    # Save progress after fine-grained extraction
    if progress_callback and not skip_fine:
        progress_callback({
            "event_id": event["event_id"],
            "stage": "paragraph",
            "para_progress": 0,
            "triples": triples,
        })
        print(f"  💾 Fine-grained stage done")
    
    # # 2. Paragraph-level extraction (commented out; paragraph level is not used)
    # if not skip_para and len(paragraph_chunks) > 0:
    #     print(f"  → Paragraph-level extraction: {len(paragraph_chunks)} paragraphs")
    #     para_start = time.time()
    #     for idx, chunk in enumerate(paragraph_chunks):
    #         if idx < start_para_idx:
    #             continue
    #         chunk_id = f"paragraph_{idx:03d}"
    #         chunk_triples = extract_triples(
    #             chunk,
    #             PARAGRAPH_PROMPT,
    #             "paragraph",
    #             key_entities,
    #             event_meta,
    #             chunk_id,
    #             extract_model,
    #             extract_tokenizer,
    #             max_new_tokens,
    #             debug_dir=debug_dir,
    #         )
    #         triples.extend(chunk_triples)
    #         
    #         # Save progress after each paragraph
    #         if progress_callback:
    #             progress_callback({
    #                 "event_id": event["event_id"],
    #                 "stage": "paragraph",
    #                 "para_progress": idx + 1,
    #                 "triples": triples,
    #             })
    #     
    #     para_time = time.time() - para_start
    #     print(f"    Paragraph-level triples: +{len([t for t in triples if t.get('level')=='paragraph'])}, time: {para_time:.1f}s")
    # 
    # # Save progress after the paragraph level
    # if progress_callback and not skip_para:
    #     progress_callback({
    #         "event_id": event["event_id"],
    #         "stage": "event",
    #         "triples": triples,
    #     })
    #     print(f"  💾 Paragraph-level stage done")
    
    # 3. Event-level extraction
    if not skip_event and global_chunk:
        print(f"  → Event-level extraction")
        event_start = time.time()
        event_triples = extract_triples(
            global_chunk,
            EVENT_PROMPT,
            "event",
            key_entities,
            event_meta,
            "event_full",
            extract_model,
            extract_tokenizer,
            max_new_tokens,
            debug_dir=debug_dir,
        )
        triples.extend(event_triples)
        event_time = time.time() - event_start
        print(f"    Event-level triples: +{len(event_triples)}, total: {len(triples)}, time: {event_time:.1f}s")
    
    # Save progress after extraction
    if progress_callback:
        progress_callback({
            "event_id": event["event_id"],
            "stage": "completed",
            "triples": triples,
        })
        print(f"  💾 Extraction stage done")
    
    # Filter: keep only triples containing key entities
    filtered_triples = [
        t for t in triples 
        if is_key_entity_triple(t, key_entities_normalized)
    ]
    
    # Mark key entities
    filtered_triples = mark_key_entities(filtered_triples, key_entities_normalized)
    
    print(f"  ✓ Event extraction done: {len(triples)} → {len(filtered_triples)} triples (after filtering)")
    
    return {
        "event_id": event["event_id"],
        "title": event["title"],
        "start": event["start"],
        "end": event["end"],
        "triples": filtered_triples,
    }


def load_progress(progress_path: Path):
    """Load the progress file."""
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
    """Save progress (including disambiguation caches)."""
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


def disambiguate_event_triples(event_payload: Dict[str, Any],
                                disamb_model, 
                                disamb_tokenizer,
                                entity_bank: Dict[str, Dict[str, Any]],
                                relation_bank: Dict[str, Dict[str, Any]],
                                max_new_tokens: int = 1024,
                                entity_cache: Dict[str, str] = None,
                                relation_cache: Dict[str, str] = None,
                                debug_dir: str = None):
    """Disambiguate triples (with cache acceleration)."""
    triples = event_payload["triples"]
    if not triples:
        return event_payload
    
    # Initialize caches
    if entity_cache is None:
        entity_cache = {}
    if relation_cache is None:
        relation_cache = {}
    
    print(f"  → Entity disambiguation (subjects + objects together)")
    disamb_start = time.time()
    
    # Disambiguate subject and object entities together
    subj_mentions = [t["subject"] for t in triples]
    obj_mentions = [t["object"] for t in triples]
    all_entity_mentions = subj_mentions + obj_mentions
    
    entity_map, modified_entity_groups, wrong_entity_disamb = batch_disambiguate(
        all_entity_mentions,
        entity_bank,
        "entity",
        disamb_model,
        disamb_tokenizer,
        max_new_tokens=8192,
        disamb_cache=entity_cache,
        debug_dir=debug_dir,
    )
    
    # 🔄 If there are wrong entity disambiguations, retry them in batches
    if wrong_entity_disamb:
        print(f"  ⚠️ Detected {len(wrong_entity_disamb)} wrong entity disambiguations, retrying...", flush=True)
        corrected_entity_map = retry_wrong_disambiguations(
            wrong_entity_disamb,
            entity_bank,
            "entity",
            disamb_model,
            disamb_tokenizer,
            max_new_tokens=8192,
            max_retries=5,
            retry_batch_size=5,
            disamb_cache=entity_cache,
            debug_dir=debug_dir
        )
        # Update entity_map
        entity_map.update(corrected_entity_map)
        print(f"  ✅ Entity retry done, corrected {len(corrected_entity_map)}", flush=True)
    
    # Split back into subject/object mappings (keys are normalized mentions; the normalized key is also used when applying)
    subject_map: Dict[str, str] = {}
    object_map: Dict[str, str] = {}
    for m in subj_mentions:
        n = normalize_string(m)
        if not n:
            continue
        subject_map[n] = entity_map.get(n, n)
    for m in obj_mentions:
        n = normalize_string(m)
        if not n:
            continue
        object_map[n] = entity_map.get(n, n)
    
    # Relations
    relation_map, modified_relation_groups, wrong_relation_disamb = batch_disambiguate(
        [t["relation"] for t in triples],
        relation_bank,
        "relation",
        disamb_model,
        disamb_tokenizer,
        max_new_tokens=8192,
        disamb_cache=relation_cache,
        debug_dir=debug_dir,
    )
    
    # 🔄 If there are wrong relation disambiguations, retry them in batches
    if wrong_relation_disamb:
        print(f"  ⚠️ Detected {len(wrong_relation_disamb)} wrong relation disambiguations, retrying...", flush=True)
        corrected_relation_map = retry_wrong_disambiguations(
            wrong_relation_disamb,
            relation_bank,
            "relation",
            disamb_model,
            disamb_tokenizer,
            max_new_tokens=8192,
            max_retries=5,
            retry_batch_size=5,
            disamb_cache=relation_cache,
            debug_dir=debug_dir
        )
        # Update relation_map
        relation_map.update(corrected_relation_map)
        print(f"  ✅ Relation retry done, corrected {len(corrected_relation_map)}", flush=True)
    
    disamb_time = time.time() - disamb_start
    print(f"    Disambiguation done: {len(set(subject_map.values()))} subjects, "
          f"{len(set(object_map.values()))} objects, "
          f"{len(set(relation_map.values()))} relations, "
          f"time: {disamb_time:.1f}s")
    
    # 🔍 Detect abnormal merges (only check groups modified in this call)
    print(f"  🔍 Detecting abnormal merges...")
    anomaly_entities = []
    anomaly_relations = []
    
    # Detect abnormal groups in the entity bank (only those modified in this call)
    for canonical in modified_entity_groups:
        if canonical not in entity_bank:
            continue  # may have been renamed
        
        mentions_dict = entity_bank[canonical].get("mentions", {})
        if not isinstance(mentions_dict, dict):
            mentions_dict = {m: 1 for m in mentions_dict}
        
        anomaly_msg = detect_anomaly_merge(canonical, mentions_dict, "entity")
        if anomaly_msg:
            anomaly_entities.append((canonical, mentions_dict, anomaly_msg))
    
    # Detect abnormal groups in the relation bank (only those modified in this call)
    for canonical in modified_relation_groups:
        if canonical not in relation_bank:
            continue  # may have been renamed
        
        mentions_dict = relation_bank[canonical].get("mentions", {})
        if not isinstance(mentions_dict, dict):
            mentions_dict = {m: 1 for m in mentions_dict}
        
        anomaly_msg = detect_anomaly_merge(canonical, mentions_dict, "relation")
        if anomaly_msg:
            anomaly_relations.append((canonical, mentions_dict, anomaly_msg))
    
    # Repair abnormal entity groups (batch processing)
    all_entity_fixes = {}  # collect the mappings of all entity repairs
    if anomaly_entities:
        print(f"  ⚠️ Detected {len(anomaly_entities)} abnormal entity groups, starting batch repair...")
        for canonical, mentions_freq, anomaly_msg in anomaly_entities:
            print(f"  ⚠️ {anomaly_msg}")
            # Call the repair function
            fixed_mapping = fix_over_merged_group(
                canonical, mentions_freq, entity_bank, "entity",
                disamb_model, disamb_tokenizer, max_new_tokens,
                disamb_cache=entity_cache, debug_dir=debug_dir
            )
            all_entity_fixes.update(fixed_mapping)
    
    # Repair abnormal relation groups (batch processing)
    all_relation_fixes = {}  # collect the mappings of all relation repairs
    if anomaly_relations:
        print(f"  ⚠️ Detected {len(anomaly_relations)} abnormal relation groups, starting batch repair...")
        for canonical, mentions_freq, anomaly_msg in anomaly_relations:
            print(f"  ⚠️ {anomaly_msg}")
            # Call the repair function
            fixed_mapping = fix_over_merged_group(
                canonical, mentions_freq, relation_bank, "relation",
                disamb_model, disamb_tokenizer, max_new_tokens,
                disamb_cache=relation_cache, debug_dir=debug_dir
            )
            all_relation_fixes.update(fixed_mapping)
    
    # ℹ️ The cache is already updated in individual_disambiguate_single; no need to update again
    if all_entity_fixes or all_relation_fixes:
        print(f"  ✅ Anomaly repair done ({len(all_entity_fixes)} entities, {len(all_relation_fixes)} relations)")
    
    # 📝 Merge mappings (initial disambiguation + repair results)
    print(f"  📝 Applying final disambiguation results to triples...")
    
    # Merge entity mappings: if repaired, prefer the repaired mapping
    final_subject_map = {}
    for m in subj_mentions:
        n = normalize_string(m)
        if not n:
            continue
        # Apply the initial disambiguation first
        canonical = subject_map.get(n, n)
        # If this canonical was repaired, use the repaired one
        if canonical in all_entity_fixes:
            canonical = all_entity_fixes[canonical]
        final_subject_map[n] = canonical
    
    final_object_map = {}
    for m in obj_mentions:
        n = normalize_string(m)
        if not n:
            continue
        canonical = object_map.get(n, n)
        if canonical in all_entity_fixes:
            canonical = all_entity_fixes[canonical]
        final_object_map[n] = canonical
    
    # Merge relation mappings
    final_relation_map = {}
    for t in triples:
        rel_norm = normalize_string(t["relation"])
        if not rel_norm:
            continue
        canonical = relation_map.get(rel_norm, rel_norm)
        if canonical in all_relation_fixes:
            canonical = all_relation_fixes[canonical]
        final_relation_map[rel_norm] = canonical
    
    # Apply to triples in one pass (only once!)
    resolved_triples = []
    for triple in triples:
        subj_norm = normalize_string(triple["subject"])
        obj_norm = normalize_string(triple["object"])
        rel_norm = normalize_string(triple["relation"])
        
        triple["subject"] = final_subject_map.get(subj_norm, subj_norm)
        triple["object"] = final_object_map.get(obj_norm, obj_norm)
        triple["relation"] = final_relation_map.get(rel_norm, rel_norm)
        resolved_triples.append(triple)
    
    # 🔧 Deduplicate after disambiguation (based on the disambiguated subject, relation, object)
    seen = set()
    deduped_triples: List[Dict[str, Any]] = []
    for triple in resolved_triples:
        # Build a unique key: (subject, relation, object)
        triple_key = (triple["subject"], triple["relation"], triple["object"])
        if triple_key not in seen:
            seen.add(triple_key)
            deduped_triples.append(triple)
    
    if len(deduped_triples) < len(resolved_triples):
        print(f"    🔧 Post-disambiguation dedup: {len(resolved_triples)} → {len(deduped_triples)} triples")
    
    print(f"  ✓ Disambiguation done: {len(deduped_triples)} triples")
    
    event_payload["triples"] = deduped_triples
    return event_payload


def detect_anomaly_merge(canonical: str, mentions_freq: Dict[str, int], kind: str = "entity") -> str:
    """
    Detect abnormal merges (protection against over-merging).
    
    Returns a description string if an anomaly is detected, or None if normal.
    """
    mentions_list = list(mentions_freq.keys())
    
    # Rule 1: a single group contains too many distinct mentions (possible over-merging)
    if len(mentions_freq) > 50:
        return f"contains {len(mentions_freq)} mentions (above threshold 50)"
    
    # Rule 2: mix of proper nouns and common words
    proper_nouns = [m for m in mentions_list if m and m[0].isupper()]
    common_words = [m for m in mentions_list if m and m[0].islower()]
    
    if len(proper_nouns) > 10 and len(common_words) > 10:
        return f"contains both {len(proper_nouns)} proper nouns and {len(common_words)} common words"
    
    return None


def append_to_global_banks(global_bank_dir: Path, 
                           entity_delta: Dict[str, Dict[str, int]], 
                           relation_delta: Dict[str, Dict[str, int]]):
    """
    Append the frequencies newly added by the current event to the global bank (with file lock + anomaly detection).
    
    Args:
        global_bank_dir: global bank directory
        entity_delta: entity frequencies newly added by the current event {canonical: {mention: count}}
        relation_delta: relation frequencies newly added by the current event {canonical: {mention: count}}
    
    Workflow:
        1. 🔒 Acquire the file lock
        2. 📖 Read the existing global bank
        3. ➕ Accumulate the new frequencies
        4. 🎯 Re-pick the most frequent mention as the canonical key
        5. 💾 Save (atomic write)
        6. 🔓 Release the lock
    """
    global_bank_dir.mkdir(parents=True, exist_ok=True)
    lock_file = global_bank_dir / ".bank_lock"
    
    # 🔒 Acquire the file lock (wait for other processes to release it)
    with open(lock_file, "w") as lock_fd:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)  # exclusive lock; blocks until available
        
        try:
            # === Entity bank ===
            entity_bank_path = global_bank_dir / "entity_bank.json"
            
            # 1. Read the existing global bank
            if entity_bank_path.exists():
                try:
                    with entity_bank_path.open("r", encoding="utf-8") as f:
                        global_entity_bank = json.load(f)
                except Exception as e:
                    print(f"  ⚠️  Failed to read global entity bank: {e}; creating a new bank")
                    global_entity_bank = {}
            else:
                global_entity_bank = {}
            
            # 2. Accumulate the new frequencies
            for canonical, mentions_freq in entity_delta.items():
                # 🛡️ Anomaly detection: check for over-merging
                if detect_anomaly_merge(canonical, mentions_freq, kind="entity"):
                    print(f"  ⚠️  Skipping possibly abnormal entity group: '{canonical}'")
                    continue  # skip this group; do not append it to the global bank
                
                # 🔍 Find whether this group already exists via mention overlap (rather than comparing canonical keys)
                # This identifies the same group correctly even if the canonical key changed
                delta_mentions_set = set(mentions_freq.keys())
                matched_existing: List[str] = []
                
                for existing_c, existing_data in global_entity_bank.items():
                    existing_mentions = existing_data.get("mentions", {})
                    if not isinstance(existing_mentions, dict):
                        existing_mentions = {m: 1 for m in existing_mentions}
                    existing_mentions_set = set(existing_mentions.keys())
                    
                    # Any overlap means it is the same group
                    if delta_mentions_set & existing_mentions_set:
                        matched_existing.append(existing_c)
                
                # 🛡️ If the overlap hits multiple groups, the global bank is already conflicting/polluted; writing would spread the pollution
                if len(matched_existing) > 1:
                    print(
                        f"  ⚠️  Skipping possibly abnormal entity delta: '{canonical}' overlaps in mentions with {len(matched_existing)} groups in the global bank"
                    )
                    print(f"     Matched groups (first 3): {matched_existing[:3]}")
                    continue
                
                existing_canonical = matched_existing[0] if matched_existing else None
                if existing_canonical:
                    # Accumulate frequencies into the existing group
                    existing_mentions = global_entity_bank[existing_canonical]["mentions"]
                    if not isinstance(existing_mentions, dict):
                        existing_mentions = {m: 1 for m in existing_mentions}
                    
                    for mention, count in mentions_freq.items():
                        existing_mentions[mention] = existing_mentions.get(mention, 0) + count
                    
                    global_entity_bank[existing_canonical]["mentions"] = existing_mentions
                    
                    # 🎯 Re-pick the most frequent mention as the canonical key
                    most_common = max(existing_mentions.items(), key=lambda x: x[1])[0]
                    if most_common != existing_canonical:
                        # 🛡️ Prevent key overwrite: if most_common is already another group's canonical, do not overwrite; keep the original key
                        if most_common in global_entity_bank and most_common != existing_canonical:
                            print(
                                f"  ⚠️  Canonical rename conflict: '{existing_canonical}' → '{most_common}', but '{most_common}' already exists in the global bank; skipping rename"
                            )
                        else:
                            global_entity_bank[most_common] = global_entity_bank.pop(existing_canonical)
                else:
                    # New group: if the canonical already exists (same name, different group is unlikely but must not be overwritten), merge into that group to avoid data loss
                    if canonical in global_entity_bank:
                        existing_mentions = global_entity_bank[canonical].get("mentions", {})
                        if not isinstance(existing_mentions, dict):
                            existing_mentions = {m: 1 for m in existing_mentions}
                        for mention, count in mentions_freq.items():
                            existing_mentions[mention] = existing_mentions.get(mention, 0) + count
                        global_entity_bank[canonical]["mentions"] = existing_mentions
                    else:
                        global_entity_bank[canonical] = {"mentions": mentions_freq.copy()}
            
            # 3. Save (atomic write)
            tmp_entity_path = entity_bank_path.with_suffix(".tmp")
            with tmp_entity_path.open("w", encoding="utf-8") as f:
                json.dump(global_entity_bank, f, ensure_ascii=False, indent=2)
            tmp_entity_path.replace(entity_bank_path)
            
            # === Relation bank (same logic) ===
            relation_bank_path = global_bank_dir / "relation_bank.json"
            
            if relation_bank_path.exists():
                try:
                    with relation_bank_path.open("r", encoding="utf-8") as f:
                        global_relation_bank = json.load(f)
                except Exception as e:
                    print(f"  ⚠️  Failed to read global relation bank: {e}; creating a new bank")
                    global_relation_bank = {}
            else:
                global_relation_bank = {}
            
            for canonical, mentions_freq in relation_delta.items():
                # 🛡️ Anomaly detection: check for over-merging
                if detect_anomaly_merge(canonical, mentions_freq, kind="relation"):
                    print(f"  ⚠️  Skipping possibly abnormal relation group: '{canonical}'")
                    continue  # skip this group; do not append it to the global bank
                
                # 🔍 Find whether this group already exists via mention overlap
                delta_mentions_set = set(mentions_freq.keys())
                matched_existing: List[str] = []
                
                for existing_c, existing_data in global_relation_bank.items():
                    existing_mentions = existing_data.get("mentions", {})
                    if not isinstance(existing_mentions, dict):
                        existing_mentions = {m: 1 for m in existing_mentions}
                    existing_mentions_set = set(existing_mentions.keys())
                    
                    # Any overlap means it is the same group
                    if delta_mentions_set & existing_mentions_set:
                        matched_existing.append(existing_c)
                
                if len(matched_existing) > 1:
                    print(
                        f"  ⚠️  Skipping possibly abnormal relation delta: '{canonical}' overlaps in mentions with {len(matched_existing)} groups in the global bank"
                    )
                    print(f"     Matched groups (first 3): {matched_existing[:3]}")
                    continue
                
                existing_canonical = matched_existing[0] if matched_existing else None
                
                if existing_canonical:
                    existing_mentions = global_relation_bank[existing_canonical]["mentions"]
                    if not isinstance(existing_mentions, dict):
                        existing_mentions = {m: 1 for m in existing_mentions}
                    
                    for mention, count in mentions_freq.items():
                        existing_mentions[mention] = existing_mentions.get(mention, 0) + count
                    
                    global_relation_bank[existing_canonical]["mentions"] = existing_mentions
                    
                    most_common = max(existing_mentions.items(), key=lambda x: x[1])[0]
                    if most_common != existing_canonical:
                        if most_common in global_relation_bank and most_common != existing_canonical:
                            print(
                                f"  ⚠️  Canonical rename conflict: '{existing_canonical}' → '{most_common}', but '{most_common}' already exists in the global bank; skipping rename"
                            )
                        else:
                            global_relation_bank[most_common] = global_relation_bank.pop(existing_canonical)
                else:
                    if canonical in global_relation_bank:
                        existing_mentions = global_relation_bank[canonical].get("mentions", {})
                        if not isinstance(existing_mentions, dict):
                            existing_mentions = {m: 1 for m in existing_mentions}
                        for mention, count in mentions_freq.items():
                            existing_mentions[mention] = existing_mentions.get(mention, 0) + count
                        global_relation_bank[canonical]["mentions"] = existing_mentions
                    else:
                        global_relation_bank[canonical] = {"mentions": mentions_freq.copy()}
            
            tmp_relation_path = relation_bank_path.with_suffix(".tmp")
            with tmp_relation_path.open("w", encoding="utf-8") as f:
                json.dump(global_relation_bank, f, ensure_ascii=False, indent=2)
            tmp_relation_path.replace(relation_bank_path)
            
        finally:
            # Release the lock
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description="Extract knowledge triples involving key entities and merge them with the summary triples")
    parser.add_argument("--events-input", required=True, help="Path to the event analysis JSON file")
    parser.add_argument("--key-entities-input", required=True, help="Path to the key entities JSON file (step 2 output; all key entities are used)")
    parser.add_argument("--summary-triples-input", required=True, help="Path to the summary triples JSON file")
    parser.add_argument("--output-dir", default=None, help="Output directory (takes precedence over --output-base; no subdirectory is created)")
    parser.add_argument("--output-base", default="./outputs/key_entity_triples", help="Base output directory")
    parser.add_argument("--extract-model", default="Qwen/Qwen3.5-27B", help="Extraction model (HF ID or local path)")
    parser.add_argument("--disamb-model", default="Qwen/Qwen3.5-27B", help="Disambiguation model (HF ID or local path)")
    parser.add_argument("--window-size", type=int, default=10, help="Fine-grained window size (sentences)")
    parser.add_argument("--stride", type=int, default=8, help="Stride of the fine-grained sliding window")
    parser.add_argument("--max-new-tokens", type=int, default=8192, help="Max new tokens per generation")
    parser.add_argument("--progress-file", default="key_entity_triples_progress.json", help="Progress file name for resuming")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Ignore any existing progress file and start from scratch")
    parser.add_argument("--global-cache", help="Global disambiguation cache file (default: global/disamb_cache.json under the same outputs root as the output directory)")
    parser.add_argument("--no-global-cache", action="store_true", help="Disable the global disambiguation cache")
    parser.add_argument("--use-global-bank", action="store_true",
                        help="Use the global bank / global disambiguation cache for disambiguation; by default only the current video's local bank is used, but the global bank is still updated")
    parser.set_defaults(resume=True)
    args = parser.parse_args()

    events_path = Path(args.events_input)
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        input_stem = events_path.stem
        safe_stem = re.sub(r'[^\w\-_]', '_', input_stem)
        output_dir = Path(args.output_base) / safe_stem
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ Output directory: {output_dir}")

    outputs_root = infer_outputs_root(output_dir, args.output_base)
    global_bank_dir = outputs_root / "global"
    default_global_cache = global_bank_dir / "disamb_cache.json"
    
    # Load key entities (read all key entities output by step 2 directly)
    key_entity_path = Path(args.key_entities_input)
    print(f"✓ Using all key entities output by step 2 (no further filtering)")
    
    key_entities, key_entities_normalized = load_key_entities(key_entity_path)
    
    # Load summary triples (as the base; not re-disambiguated)
    summary_triples_path = Path(args.summary_triples_input)
    summary_events, _entity_bank_local, _relation_bank_local = load_summary_triples(summary_triples_path)
    
    # 🌍 By default the global bank is only an update target; it is used as the disambiguation base only with --use-global-bank
    # Same root as the actual output directory: outputs/global or outputs_batch/global
    global_bank_dir.mkdir(parents=True, exist_ok=True)
    global_entity_bank_path = global_bank_dir / "entity_bank.json"
    global_relation_bank_path = global_bank_dir / "relation_bank.json"
    
    # 💾 Back up the global bank (before every run)
    # Include microseconds and pid to avoid backup file name collisions from concurrent / same-second runs
    backup_timestamp = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_pid{os.getpid()}"
    backup_dir = global_bank_dir / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    
    if global_entity_bank_path.exists():
        backup_entity_path = backup_dir / f"entity_bank_backup_{backup_timestamp}.json"
        shutil.copy2(global_entity_bank_path, backup_entity_path)
        print(f"✓ Backed up global entity bank: {backup_entity_path}")
    
    if global_relation_bank_path.exists():
        backup_relation_path = backup_dir / f"relation_bank_backup_{backup_timestamp}.json"
        shutil.copy2(global_relation_bank_path, backup_relation_path)
        print(f"✓ Backed up global relation bank: {backup_relation_path}")
    
    # Back up the global cache (if it exists)
    if not args.no_global_cache:
        cache_file = Path(args.global_cache) if args.global_cache else default_global_cache
        if cache_file.exists():
            backup_cache_path = backup_dir / f"global_cache_backup_{backup_timestamp}.json"
            shutil.copy2(cache_file, backup_cache_path)
            print(f"✓ Backed up global cache: {backup_cache_path}\n")
    
    entity_bank: Dict[str, Dict[str, Any]] = {}
    relation_bank: Dict[str, Dict[str, Any]] = {}
    
    if args.use_global_bank and global_entity_bank_path.exists():
        try:
            with global_entity_bank_path.open("r", encoding="utf-8") as f:
                entity_bank = json.load(f)
            print(f"✓ Disambiguation will use the global entity bank: {global_entity_bank_path} ({len(entity_bank)} entities)")
        except Exception as e:
            print(f"⚠️  Failed to load global entity bank: {e}; using the local bank from the summary")
            entity_bank = _entity_bank_local
    else:
        if args.use_global_bank:
            print(f"⚠️  Global entity bank not found; using the local bank from the summary")
        else:
            print(f"✓ Global entity bank not used for disambiguation by default; using the local bank from the summary")
        entity_bank = _entity_bank_local
    
    if args.use_global_bank and global_relation_bank_path.exists():
        try:
            with global_relation_bank_path.open("r", encoding="utf-8") as f:
                relation_bank = json.load(f)
            print(f"✓ Disambiguation will use the global relation bank: {global_relation_bank_path} ({len(relation_bank)} relations)")
        except Exception as e:
            print(f"⚠️  Failed to load global relation bank: {e}; using the local bank from the summary")
            relation_bank = _relation_bank_local
    else:
        if args.use_global_bank:
            print(f"⚠️  Global relation bank not found; using the local bank from the summary")
        else:
            print(f"✓ Global relation bank not used for disambiguation by default; using the local bank from the summary")
        relation_bank = _relation_bank_local
    
    print(f"\n✓ Bank initialization done:")
    print(f"  Entity bank: {len(entity_bank)} canonical entities")
    print(f"  Relation bank: {len(relation_bank)} canonical relations")
    print(f"  ⚠️  Summary triples are not re-disambiguated (to save time)\n")
    
    # 📸 Save an initial bank snapshot (used to compute the delta at the end)
    entity_bank_initial = copy.deepcopy(entity_bank)
    relation_bank_initial = copy.deepcopy(relation_bank)
    
    # Mark key entities in the summary triples (no filtering; keep everything)
    print(f"Processing summary triples (keeping all, marking key entities only)...")
    total_summary_count = sum(len(e.get("triples", [])) for e in summary_events)
    
    for event in summary_events:
        # Mark key entities
        event["triples"] = mark_key_entities(event.get("triples", []), key_entities_normalized)
        
        # Mark source and disambiguation status (no filtering)
        for triple in event["triples"]:
            triple["source"] = "summary"
            triple["is_disambiguated"] = True
    
    key_entity_count = sum(
        1 for e in summary_events 
        for t in e.get("triples", []) 
        if t.get("is_key_entity_subject") or t.get("is_key_entity_object")
    )
    if total_summary_count > 0:
        print(f"  Summary triples: {total_summary_count} (with key entities: {key_entity_count}, {key_entity_count*100/total_summary_count:.1f}%)\n")
    else:
        print(f"  Summary triples: 0\n")
    
    # Load event data
    with events_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    events = data.get("analysis", {}).get("events", [])
    if not events:
        raise ValueError("No events found in the input file")
    
    progress_path = output_dir / args.progress_file

    # If the final output exists and there is no unfinished progress file, skip
    final_output = output_dir / "event_triples_merged.json"
    if final_output.exists() and not progress_path.exists():
        print(f"✓ Complete output already exists, skipping: {final_output}")
        return

    # Create the debug directory (for disambiguation inputs/outputs, failed chunks, etc.)
    debug_dir = output_dir / "debug_logs"
    debug_dir.mkdir(parents=True, exist_ok=True)
    
    # Load the extraction model
    print(f"✓ Loading extraction model: {args.extract_model}")
    extract_tokenizer, extract_model = load_model(args.extract_model)
    
    # If the disambiguation model equals the extraction model, reuse the same instance
    if args.disamb_model == args.extract_model:
        print(f"✓ Disambiguation model is the same as the extraction model; reusing instance: {args.disamb_model}")
        disamb_tokenizer, disamb_model = extract_tokenizer, extract_model
    else:
        # Load the disambiguation model (preloaded and reused for all events)
        print(f"✓ Loading disambiguation model: {args.disamb_model}")
        disamb_tokenizer, disamb_model = load_model(args.disamb_model)
    
    print(f"\n{'='*70}")
    print(f"About to process {len(events)} events (extracting from detailed_description)")
    print(f"Number of key entities: {len(key_entities)}")
    print(f"Extraction levels: fine-grained (window {args.window_size}, stride {args.stride}) + paragraph + event")
    print(f"Summary triples: {len(summary_events)} events, will be merged into the final result")
    print(f"{'='*70}\n")
    
    events_payload: List[Dict[str, Any]] = []
    processed_event_ids: List[int] = []
    current_event_partial = None
    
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
    
    # Restore progress
    if args.resume:
        progress_state = load_progress(progress_path)
        if progress_state:
            events_payload = progress_state.get("events", [])
            entity_bank_new = progress_state.get("entity_bank", {})
            relation_bank_new = progress_state.get("relation_bank", {})
            # Merge entity_bank and relation_bank (those from the summary serve as the base)
            entity_bank.update(entity_bank_new)
            relation_bank.update(relation_bank_new)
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
    
    for idx, event in enumerate(events, 1):
        if event["event_id"] in processed_set:
            print(f"—— Skipping event {event['event_id']} (already processed)")
            continue
        print(f"\n{'='*70}")
        print(f"Processing event {idx}/{len(events)}: {event['title']}")
        print(f"Time range: {event['start']:.1f}s - {event['end']:.1f}s")
        print(f"{'='*70}")
        
        event_start_time = time.time()
        
        # Check for a partial result for this event
        partial_for_this_event = None
        if current_event_partial and current_event_partial.get("event_id") == event["event_id"]:
            partial_for_this_event = current_event_partial
        
        # Extract triples (three levels)
        try:
            event_payload = extract_event_triples(
                event,
                key_entities,
                key_entities_normalized,
                extract_model,
                extract_tokenizer,
                window_size=args.window_size,
                stride=args.stride,
                max_new_tokens=args.max_new_tokens,
                debug_dir=debug_dir,
                progress_callback=save_partial_progress,
                partial_result=partial_for_this_event,
            )
        except torch.cuda.OutOfMemoryError:
            import gc
            _disamb_is_same = (disamb_model is extract_model)
            if not _disamb_is_same:
                print(f"\n  ⚠️  CUDA OOM! Releasing the disambiguation model to free GPU memory; it will be reloaded afterwards...")
                del disamb_model
                del disamb_tokenizer
                torch.cuda.empty_cache()
                gc.collect()
                print(f"  ✓ Disambiguation model released, retrying extraction...")
            else:
                print(f"\n  ⚠️  CUDA OOM! (disambiguation model is the same as the extraction model; only clearing the cache before retrying)")
                torch.cuda.empty_cache()
                gc.collect()
            # Reload partial_result from the progress file (the fine-grained stage may have saved partial progress)
            _reloaded = load_progress(progress_path)
            _partial_retry = None
            if (_reloaded and
                    _reloaded.get("current_event_partial", {}).get("event_id") == event["event_id"]):
                _partial_retry = _reloaded["current_event_partial"]
                print(f"  ✓ Restored partial result from progress file (event_id={event['event_id']}), continuing")
            event_payload = extract_event_triples(
                event,
                key_entities,
                key_entities_normalized,
                extract_model,
                extract_tokenizer,
                window_size=args.window_size,
                stride=args.stride,
                max_new_tokens=args.max_new_tokens,
                debug_dir=debug_dir,
                progress_callback=save_partial_progress,
                partial_result=_partial_retry,
            )
            # Reload the disambiguation model
            if not _disamb_is_same:
                print(f"  ⟳ Reloading disambiguation model: {args.disamb_model}")
                disamb_tokenizer, disamb_model = load_model(args.disamb_model)
                print(f"  ✓ Disambiguation model reloaded")
        
        # Mark the source as detailed (pending disambiguation)
        for triple in event_payload.get("triples", []):
            triple["source"] = "detailed"
            triple["is_disambiguated"] = False
        
        # If there are triples, disambiguate them
        if event_payload["triples"]:
            # Load the disambiguation model
            # The disambiguation model is preloaded once (no per-call reload)
            # print(f"  ⟳ Loading disambiguation model: {args.disamb_model}")
            # print(f"  ℹ️  Matching against {len(entity_bank)} existing entities and {len(relation_bank)} existing relations")
            # load_start = time.time()
            # disamb_tokenizer, disamb_model = load_model(args.disamb_model)
            # load_time = time.time() - load_start
            # print(f"  ✓ Disambiguation model loaded in {load_time:.1f}s")
            print(f"  ℹ️  Using the preloaded disambiguation model ({len(entity_bank)} entities, {len(relation_bank)} relations)")
            
            # Disambiguation (using the summary entity bank as the base + cache acceleration)
            event_payload = disambiguate_event_triples(
                event_payload,
                disamb_model,
                disamb_tokenizer,
                entity_bank,
                relation_bank,
                max_new_tokens=1024,
                entity_cache=entity_disamb_cache,
                relation_cache=relation_disamb_cache,
                debug_dir=str(debug_dir),
            )
            
            # Mark as disambiguated
            for triple in event_payload.get("triples", []):
                triple["is_disambiguated"] = True
            
            # Commented out: the disambiguation model is preloaded and released once at the end
            # print(f"  ⟳ Releasing disambiguation model...")
            # import gc
            # del disamb_model
            # del disamb_tokenizer
            # torch.cuda.empty_cache()
            # gc.collect()
            # print(f"  ✓ Disambiguation model released")
        
        events_payload.append(event_payload)
        processed_event_ids.append(event["event_id"])
        processed_set.add(event["event_id"])
        save_progress(progress_path, events_payload, entity_bank, relation_bank, processed_event_ids,
                     entity_disamb_cache=entity_disamb_cache,
                     relation_disamb_cache=relation_disamb_cache)
        
        event_total_time = time.time() - event_start_time
        current_triples = sum(len(e['triples']) for e in events_payload)
        current_key_triples = sum(
            1 for e in events_payload 
            for t in e.get('triples', []) 
            if t.get('is_key_entity_subject') or t.get('is_key_entity_object')
        )
        print(f"✓ Completed {len(processed_event_ids)}/{total_events} events, this event took {event_total_time:.1f}s")
        print(f"  Entity bank: {len(entity_bank)}, relation bank: {len(relation_bank)}")
        print(f"  Total triples so far: {current_triples} (with key entities: {current_key_triples})\n")
    
    # Merge the summary and newly extracted triples
    print(f"\n{'='*70}")
    print("Merging summary and detailed triples...")
    print(f"{'='*70}")
    
    # Build an event ID -> event map (O(1) lookup)
    summary_event_map = {e["event_id"]: e for e in summary_events}
    new_event_map = {e["event_id"]: e for e in events_payload}
    
    # Merge triples
    merged_events = []
    all_event_ids = sorted(set(list(summary_event_map.keys()) + list(new_event_map.keys())))
    
    for event_id in all_event_ids:
        merged_event = {
            "event_id": event_id,
            "title": "",
            "start": 0,
            "end": 0,
            "triples": [],
        }
        
        # Get metadata and triples from the summary
        if event_id in summary_event_map:
            sum_event = summary_event_map[event_id]
            merged_event["title"] = sum_event.get("title", "")
            merged_event["start"] = sum_event.get("start", 0)
            merged_event["end"] = sum_event.get("end", 0)
            merged_event["triples"].extend(sum_event.get("triples", []))
        
        # Get data from the newly extracted results and merge
        if event_id in new_event_map:
            new_event = new_event_map[event_id]
            # If the summary has no metadata, use the detailed one
            if not merged_event["title"]:
                merged_event["title"] = new_event.get("title", "")
                merged_event["start"] = new_event.get("start", 0)
                merged_event["end"] = new_event.get("end", 0)
            merged_event["triples"].extend(new_event.get("triples", []))
        
        merged_events.append(merged_event)
    
    total_triples_sum = sum(len(e.get("triples", [])) for e in summary_events)
    total_triples_new = sum(len(e.get("triples", [])) for e in events_payload)
    total_triples_merged = sum(len(e.get("triples", [])) for e in merged_events)
    
    # Count triples containing key entities
    key_triple_count_sum = sum(
        1 for e in summary_events 
        for t in e.get("triples", []) 
        if t.get("is_key_entity_subject") or t.get("is_key_entity_object")
    )
    key_triple_count_new = sum(
        1 for e in events_payload 
        for t in e.get("triples", []) 
        if t.get("is_key_entity_subject") or t.get("is_key_entity_object")
    )
    key_triple_count_merged = sum(
        1 for e in merged_events 
        for t in e.get("triples", []) 
        if t.get("is_key_entity_subject") or t.get("is_key_entity_object")
    )
    
    print(f"  Summary triples: {total_triples_sum} (with key entities: {key_triple_count_sum})")
    print(f"  Detailed triples: {total_triples_new} (with key entities: {key_triple_count_new})")
    print(f"  Merged total: {total_triples_merged} (with key entities: {key_triple_count_merged})")
    
    # Save results
    print(f"\nSaving final results...")
    
    with (output_dir / "event_triples_merged.json").open("w", encoding="utf-8") as f:
        json.dump({"events": merged_events}, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Merged event triples: {output_dir / 'event_triples_merged.json'}")
    
    with (output_dir / "event_triples_detailed_only.json").open("w", encoding="utf-8") as f:
        json.dump({"events": events_payload}, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Detailed triples: {output_dir / 'event_triples_detailed_only.json'}")
    
    # Save the local bank (snapshot of the current step)
    with (output_dir / "entity_bank.json").open("w", encoding="utf-8") as f:
        json.dump(entity_bank, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Entity bank (local): {output_dir / 'entity_bank.json'} ({len(entity_bank)} entities)")
    
    with (output_dir / "relation_bank.json").open("w", encoding="utf-8") as f:
        json.dump(relation_bank, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Relation bank (local): {output_dir / 'relation_bank.json'} ({len(relation_bank)} relations)")
    
    # 🌍 Save to the global bank (with file lock, append mode)
    # Make sure the same path is used as at initialization
    
    # Compute the delta (against the bank as initially loaded)
    # Key point: identify the same group via mention overlap, not via the canonical key
    entity_delta = {}
    
    # Build the mentions -> canonical mapping of the initial bank
    init_mentions_to_canonical = {}
    for init_canonical, init_data in entity_bank_initial.items():
        init_mentions_dict = init_data.get("mentions", {})
        if not isinstance(init_mentions_dict, dict):
            init_mentions_dict = {m: 1 for m in init_mentions_dict}
        for mention in init_mentions_dict.keys():
            init_mentions_to_canonical[mention] = init_canonical
    
    for canonical, data in entity_bank.items():
        current_mentions = data.get("mentions", {})
        if not isinstance(current_mentions, dict):
            current_mentions = {m: 1 for m in current_mentions}
        
        # 🔍 Find the matching initial group(s) via mention overlap (detect multi-group merges)
        matching_init_canonicals = set()  # may match multiple initial groups
        for mention in current_mentions.keys():
            if mention in init_mentions_to_canonical:
                matching_init_canonicals.add(init_mentions_to_canonical[mention])
        
        # 🛡️ Detect abnormal merges: if the current group matches multiple initial groups, a wrong merge occurred
        if len(matching_init_canonicals) > 1:
            print(f"  ⚠️ Warning: entity group '{canonical}' contains mentions from {len(matching_init_canonicals)} different initial groups")
            print(f"     This may be over-merging caused by disambiguation errors! Initial groups: {list(matching_init_canonicals)[:3]}...")
            # Use the first matched group as the reference (not a perfect solution)
        
        matching_init_canonical = matching_init_canonicals.pop() if matching_init_canonicals else None
        
        if matching_init_canonical:
            init_mentions = entity_bank_initial[matching_init_canonical].get("mentions", {})
            if not isinstance(init_mentions, dict):
                init_mentions = {m: 1 for m in init_mentions}
            
            delta_mentions = {}
            for mention, count in current_mentions.items():
                init_count = init_mentions.get(mention, 0)
                if count > init_count:
                    delta_mentions[mention] = count - init_count
            if delta_mentions:
                entity_delta[canonical] = delta_mentions
        else:
            # New group: everything is delta
            entity_delta[canonical] = current_mentions.copy()
    
    # Build the mentions -> canonical mapping of the initial relation bank
    relation_delta = {}
    init_rel_mentions_to_canonical = {}
    for init_canonical, init_data in relation_bank_initial.items():
        init_mentions_dict = init_data.get("mentions", {})
        if not isinstance(init_mentions_dict, dict):
            init_mentions_dict = {m: 1 for m in init_mentions_dict}
        for mention in init_mentions_dict.keys():
            init_rel_mentions_to_canonical[mention] = init_canonical
    
    for canonical, data in relation_bank.items():
        current_mentions = data.get("mentions", {})
        if not isinstance(current_mentions, dict):
            current_mentions = {m: 1 for m in current_mentions}
        
        # 🔍 Find the matching initial group(s) via mention overlap (detect multi-group merges)
        matching_init_canonicals = set()
        for mention in current_mentions.keys():
            if mention in init_rel_mentions_to_canonical:
                matching_init_canonicals.add(init_rel_mentions_to_canonical[mention])
        
        # 🛡️ Detect abnormal merges
        if len(matching_init_canonicals) > 1:
            print(f"  ⚠️ Warning: relation group '{canonical}' contains mentions from {len(matching_init_canonicals)} different initial groups")
            print(f"     This may be over-merging caused by disambiguation errors! Initial groups: {list(matching_init_canonicals)[:3]}...")
        
        matching_init_canonical = matching_init_canonicals.pop() if matching_init_canonicals else None
        
        if matching_init_canonical:
            init_mentions = relation_bank_initial[matching_init_canonical].get("mentions", {})
            if not isinstance(init_mentions, dict):
                init_mentions = {m: 1 for m in init_mentions}
            
            delta_mentions = {}
            for mention, count in current_mentions.items():
                init_count = init_mentions.get(mention, 0)
                if count > init_count:
                    delta_mentions[mention] = count - init_count
            if delta_mentions:
                relation_delta[canonical] = delta_mentions
        else:
            relation_delta[canonical] = current_mentions.copy()
    
    append_to_global_banks(global_bank_dir, entity_delta, relation_delta)
    print(f"  ✓ Appended to global bank: {global_bank_dir}")
    
    # 🔄 Update all triples for consistency. Uses the local bank by default; reads back the global bank only when explicitly enabled.
    if args.use_global_bank:
        print(f"\n🔄 Reading the latest state from the global bank...")
    else:
        print(f"\n🔄 Updating all triples from the local bank (global bank disambiguation results not used by default)...")
    global_entity_bank_path_final = global_bank_dir / "entity_bank.json"
    global_relation_bank_path_final = global_bank_dir / "relation_bank.json"
    
    final_entity_bank = entity_bank  # in-memory bank by default
    final_relation_bank = relation_bank
    
    if args.use_global_bank and global_entity_bank_path_final.exists():
        try:
            with global_entity_bank_path_final.open("r", encoding="utf-8") as f:
                final_entity_bank = json.load(f)
            print(f"  ✓ Read global entity bank: {len(final_entity_bank)} entities")
        except Exception as e:
            print(f"  ⚠️  Failed to read global entity bank: {e}; using the in-memory bank")
    
    if args.use_global_bank and global_relation_bank_path_final.exists():
        try:
            with global_relation_bank_path_final.open("r", encoding="utf-8") as f:
                final_relation_bank = json.load(f)
            print(f"  ✓ Read global relation bank: {len(final_relation_bank)} relations")
        except Exception as e:
            print(f"  ⚠️  Failed to read global relation bank: {e}; using the in-memory bank")
    
    if args.use_global_bank:
        print(f"\n🔄 Updating all triples from the global bank...")
    updated_count_detailed = update_triples_from_banks(events_payload, final_entity_bank, final_relation_bank)
    updated_count_merged = update_triples_from_banks(merged_events, final_entity_bank, final_relation_bank)
    total_updated = updated_count_detailed + updated_count_merged
    
    if total_updated > 0:
        print(f"  ✓ Updated {updated_count_detailed} detailed triples + {updated_count_merged} merged triples")
        # Re-save the updated triples
        with (output_dir / "event_triples_merged.json").open("w", encoding="utf-8") as f:
            json.dump({"events": merged_events}, f, ensure_ascii=False, indent=2)
        with (output_dir / "event_triples_detailed_only.json").open("w", encoding="utf-8") as f:
            json.dump({"events": events_payload}, f, ensure_ascii=False, indent=2)
        print(f"  ✓ Re-saved the updated triples")
    else:
        print(f"  ✓ All triples are up to date")
    
    if progress_path.exists():
        progress_path.unlink()
        print(f"  ✓ Progress file removed")
    
    # 🌍 Save to the global disambiguation cache
    if global_cache:
        try:
            global_cache.update_from_local(entity_disamb_cache, relation_disamb_cache)
            video_id = events_path.stem  # use the file name as the video ID
            global_cache.save(video_id=video_id)
            print(f"  ✓ Global disambiguation cache updated: {global_cache.cache_file}")
            stats = global_cache.get_stats()
            print(f"    Global cache stats: {stats['entity_mappings']} entities, {stats['relation_mappings']} relations, {stats['videos_processed']} videos")
        except Exception as e:
            print(f"  ⚠️  Failed to save global cache: {e}")
    
    # Release the disambiguation model
    print(f"\nReleasing disambiguation model...")
    import gc
    del disamb_model
    del disamb_tokenizer
    torch.cuda.empty_cache()
    gc.collect()
    print(f"✓ Disambiguation model released")
    
    # Release the extraction model
    print(f"\nReleasing extraction model...")
    del extract_model
    del extract_tokenizer
    torch.cuda.empty_cache()
    gc.collect()
    print(f"✓ Extraction model released")
    
    print(f"\n{'='*70}")
    print(f"✓ All done!")
    print(f"{'='*70}")
    print(f"📊 Event statistics:")
    print(f"  Events processed: {len(merged_events)}")
    print(f"\n📈 Triple statistics:")
    print(f"  Summary triples: {total_triples_sum}")
    print(f"    └─ With key entities: {key_triple_count_sum} ({key_triple_count_sum*100/total_triples_sum:.1f}%)" if total_triples_sum > 0 else "")
    print(f"  Detailed triples: {total_triples_new}")
    print(f"    └─ With key entities: {key_triple_count_new} ({key_triple_count_new*100/total_triples_new:.1f}%)" if total_triples_new > 0 else "")
    print(f"  Merged total: {total_triples_merged}")
    print(f"    └─ With key entities: {key_triple_count_merged} ({key_triple_count_merged*100/total_triples_merged:.1f}%)" if total_triples_merged > 0 else "")
    # Count entities/relations inherited from the summary (by comparing the initial and final banks)
    initial_entity_count = len(load_summary_triples(summary_triples_path)[1])
    initial_relation_count = len(load_summary_triples(summary_triples_path)[2])
    new_entity_count = len(entity_bank) - initial_entity_count
    new_relation_count = len(relation_bank) - initial_relation_count
    
    print(f"\n🔤 Entity and relation statistics:")
    print(f"  Total canonical entities: {len(entity_bank)}")
    print(f"    └─ Inherited from summary: {initial_entity_count} (no disambiguation needed)")
    print(f"    └─ New from detailed: {new_entity_count} (disambiguated)")
    print(f"  Total canonical relations: {len(relation_bank)}")
    print(f"    └─ Inherited from summary: {initial_relation_count} (no disambiguation needed)")
    print(f"    └─ New from detailed: {new_relation_count} (disambiguated)")
    print(f"  Key entities: {len(key_entities)}")
    print(f"\n📁 Output files:")
    print(f"  Merged result: {output_dir / 'event_triples_merged.json'}")
    print(f"  Detailed: {output_dir / 'event_triples_detailed_only.json'}")
    print(f"  Entity bank: {output_dir / 'entity_bank.json'}")
    print(f"  Relation bank: {output_dir / 'relation_bank.json'}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
