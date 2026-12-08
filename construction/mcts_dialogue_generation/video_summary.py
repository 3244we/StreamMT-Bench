"""
Video summary generator: builds the overall video summary used by the judge.

Used by the S1 Mainline Value scoring dimension.

Supported strategies:
1. Load overall_narrative from the event_analysis file
2. Build a detailed summary from event titles and summaries
3. Generate the summary with the LLM
4. Load the summary from a standalone file
"""

from typing import Dict, List, Optional
from pathlib import Path
import json
from data_loader import VideoEventGraph
from llm_interface import LLMInterface


class VideoSummaryGenerator:
    """
    Video summary generator.
    Produces the overall video summary the judge uses to assess mainline value.
    """
    
    def __init__(self, llm: Optional[LLMInterface] = None):
        self.llm = llm
    
    def generate_from_event_analysis(
        self,
        event_analysis_file: str,
        graph: VideoEventGraph,
        enhance: bool = True
    ) -> str:
        """
        Load the summary from an event_analysis file.
        
        Args:
            event_analysis_file: path to the event analysis JSON
            graph: video event graph
            enhance: whether to enhance the summary (add more detail)
        
        Returns:
            video summary
        """
        try:
            with open(event_analysis_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            overall_narrative = data.get('analysis', {}).get('overall_narrative', '')
            
            if not overall_narrative:
                print(f"Warning: No overall_narrative found in {event_analysis_file}")
                return self.generate_from_events(graph)
            
            if not enhance:
                return overall_narrative
            
            # Enhance the summary with more structured information
            enhanced = self._enhance_narrative(overall_narrative, data, graph)
            return enhanced
            
        except Exception as e:
            print(f"Warning: Failed to load from {event_analysis_file}: {e}")
            return self.generate_from_events(graph)
    
    def _enhance_narrative(
        self,
        base_narrative: str,
        event_data: Dict,
        graph: VideoEventGraph,
        max_events_in_summary: int = 25
    ) -> str:
        """
        Enhance the base summary into a natural narrative,
        **using each event's summary field** to produce a rich description.
        """
        paragraphs = []
        
        # 1. First paragraph: main participants + overview
        top_entities = sorted(
            graph.core_entities.items(),
            key=lambda x: x[1].importance_score,
            reverse=True
        )[:5]
        
        if top_entities:
            entity_names = [name for name, _ in top_entities]
            if len(entity_names) >= 2:
                main_entities = " and ".join(entity_names[:2])
                paragraphs.append(f"This video documents a match between {main_entities}. {base_narrative}")
            else:
                paragraphs.append(f"This video features {entity_names[0]}. {base_narrative}")
        else:
            paragraphs.append(base_narrative)
        
        # 2. Second paragraph: main developments from the event summaries
        events = event_data.get('analysis', {}).get('events', [])
        
        if events and len(events) > 5:
            n_events = len(events)
            
            # Sample key events (opening, middle, ending)
            print(f"  - Sampling key Entwicklungen from {n_events} events...")
            key_event_indices = self._select_key_event_indices(n_events, max_events_in_summary)
            print(f"  - Selected {len(key_event_indices)} key moments for narrative summary.")
            
            # Extract key sentences from these event summaries
            key_summaries = []
            for idx in key_event_indices:
                if idx < len(events):
                    event = events[idx]
                    summary = event.get('summary', '').strip()
                    
                    if summary:
                        # Take the first meaningful sentence
                        clean_summary = self._extract_first_meaningful_sentence(summary)
                        if clean_summary:
                            key_summaries.append(clean_summary)
            
            print(f"  - Extracted {len(key_summaries)} meaningful development notes.")
            
            # Organize the key summaries into a fluent paragraph
            if key_summaries:
                # Pick the most representative sentences
                if len(key_summaries) > 5:
                    # first 2 + middle 1 + last 2
                    selected = key_summaries[:2] + [key_summaries[len(key_summaries)//2]] + key_summaries[-2:]
                else:
                    selected = key_summaries
                
                # Combine into a natural paragraph
                narrative_parts = []
                for i, summary in enumerate(selected[:5]):  # at most 5 sentences
                    if i == 0:
                        narrative_parts.append(f"The action begins as {summary.lower()}")
                    elif i == len(selected) - 1:
                        narrative_parts.append(f"ultimately {summary.lower()}")
                    elif i == len(selected) // 2:
                        narrative_parts.append(f"During a crucial moment, {summary.lower()}")
                    else:
                        narrative_parts.append(summary.lower())
                
                if narrative_parts:
                    paragraphs.append(". ".join(narrative_parts).capitalize() + ".")
        
        # 3. Third paragraph: video statistics
        metadata = event_data.get('metadata', {})
        duration = metadata.get('video_duration', 0)
        num_events = metadata.get('num_events', len(events))
        
        if duration > 0:
            minutes = duration / 60
            paragraphs.append(f"The complete footage spans approximately {minutes:.1f} minutes, capturing {num_events} distinct moments throughout this intense competition.")
        
        result = " ".join(paragraphs)
        
        # Cap the total length
        max_chars = 2000
        if len(result) > max_chars:
            result = result[:max_chars].rsplit('.', 1)[0] + "."
        
        return result
    
    def _select_key_event_indices(self, n_events: int, max_sample: int) -> List[int]:
        """
        Select key event indices.
        Strategy: beginning, end, and uniformly spaced middle.
        """
        if n_events <= max_sample:
            return list(range(n_events))
        
        indices = []
        
        # beginning (first 20%)
        head_count = max(3, n_events // 5)
        indices.extend(range(min(head_count, n_events)))
        
        # end (last 20%)
        tail_count = max(3, n_events // 5)
        indices.extend(range(max(0, n_events - tail_count), n_events))
        
        # uniform sampling of the middle
        remaining = max_sample - len(set(indices))
        if remaining > 0:
            middle_start = head_count
            middle_end = n_events - tail_count
            if middle_end > middle_start:
                step = max(1, (middle_end - middle_start) // remaining)
                middle_indices = list(range(middle_start, middle_end, step))[:remaining]
                indices.extend(middle_indices)
        
        return sorted(set(indices))
    
    def _extract_first_meaningful_sentence(self, summary: str) -> str:
        """
        Extract the first meaningful sentence from a summary,
        stripping common prefixes.
        """
        # Strip common prefixes
        prefixes_to_remove = [
            "The video segment captures",
            "The video segment shows",
            "The video segment begins with",
            "The video segment",
            "This segment captures",
            "This segment shows",
            "The scene shows",
            "The scene captures",
            "In this segment",
        ]
        
        cleaned = summary
        for prefix in prefixes_to_remove:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()
        
        # First sentence (up to the first period)
        sentences = cleaned.split('.')
        first_sentence = sentences[0].strip()
        
        # Filter too-short or too-long sentences
        if len(first_sentence) < 20 or len(first_sentence) > 200:
            # If the first sentence is unsuitable, try the second
            if len(sentences) > 1:
                second_sentence = sentences[1].strip()
                if 20 <= len(second_sentence) <= 200:
                    return second_sentence
            return ""
        
        return first_sentence
    
    def _summarize_titles(self, titles: List[str]) -> str:
        """
        Summarize event titles into a natural phrase.
        """
        if not titles:
            return ""
        
        if len(titles) == 1:
            return titles[0].lower()
        
        # Extract key themes
        key_themes = []
        for title in titles:
            title_lower = title.lower()
            # Simplify the title to its core action
            if 'goal' in title_lower or 'score' in title_lower:
                key_themes.append('scoring moments')
            elif 'penalty' in title_lower:
                key_themes.append('penalty situations')
            elif 'celebration' in title_lower:
                key_themes.append('team celebrations')
            elif 'lineup' in title_lower or 'team' in title_lower:
                key_themes.append('team presentations')
            elif 'attack' in title_lower or 'offensive' in title_lower:
                key_themes.append('offensive plays')
            elif 'defense' in title_lower or 'defensive' in title_lower:
                key_themes.append('defensive actions')
            elif 'tactical' in title_lower or 'strategy' in title_lower:
                key_themes.append('tactical adjustments')
            elif 'controversy' in title_lower or 'dispute' in title_lower:
                key_themes.append('controversial moments')
            elif 'injury' in title_lower:
                key_themes.append('injury incidents')
            elif 'final' in title_lower or 'conclusion' in title_lower:
                key_themes.append('final sequences')
            else:
                # Use the first few words of the title
                words = title.lower().split()[:4]
                key_themes.append(' '.join(words))
        
        # Deduplicate and combine
        unique_themes = []
        for theme in key_themes:
            if theme not in unique_themes:
                unique_themes.append(theme)
        
        if len(unique_themes) == 1:
            return unique_themes[0]
        elif len(unique_themes) == 2:
            return f"{unique_themes[0]} and {unique_themes[1]}"
        else:
            return f"{unique_themes[0]}, {unique_themes[1]} and {unique_themes[2]}"
    
    def _extract_key_info(self, events: List[Dict]) -> str:
        """
        Extract key information from a list of events as a natural description fragment.
        """
        key_actions = []
        
        for event in events:
            title = event.get('title', '').strip()
            summary = event.get('summary', '').strip()
            
            # Prefer the first sentence of the summary
            if summary:
                # Take the first complete sentence
                sentences = summary.replace('The video segment captures', '').replace('The video segment', '').split('.')
                first_sentence = sentences[0].strip() if sentences else ""
                
                if first_sentence and len(first_sentence) > 30:
                    # Lower-case the first letter (it follows phrases like "opens with")
                    first_sentence = first_sentence[0].lower() + first_sentence[1:]
                    key_actions.append(first_sentence)
                elif title:
                    # Summary too short: use the title
                    key_actions.append(title.lower())
            elif title:
                key_actions.append(title.lower())
        
        if not key_actions:
            return ""
        
        # Combine into a natural sentence
        if len(key_actions) == 1:
            return key_actions[0]
        elif len(key_actions) == 2:
            return f"{key_actions[0]}, then {key_actions[1]}"
        else:
            # Pick the 2-3 most representative
            selected = key_actions[:2]
            if len(key_actions) > 2:
                return f"{selected[0]}, followed by {selected[1]}, and eventually {key_actions[-1]}"
            return f"{selected[0]} and {selected[1]}"
    
    def generate_from_events(
        self,
        graph: VideoEventGraph,
        max_events_detail: int = 10
    ) -> str:
        """
        Build a summary automatically from the event graph.
        
        Args:
            graph: video event graph
            max_events_detail: number of events described in detail (half from the start, half from the end)
        
        Returns:
            video summary
        """
        parts = []
        
        # 1. Core entities
        top_entities = sorted(
            graph.core_entities.items(),
            key=lambda x: x[1].importance_score,
            reverse=True
        )[:8]
        
        if top_entities:
            entity_names = [name for name, _ in top_entities[:5]]
            print(f"  - Including top {len(entity_names)} core entities: {', '.join(entity_names)}")
            parts.append(f"This video features key participants: {', '.join(entity_names)}.")
        
        # 2. Event overview
        all_event_ids = sorted(graph.events.keys())
        if all_event_ids:
            first_event = graph.get_event(all_event_ids[0])
            last_event = graph.get_event(all_event_ids[-1])
            
            print(f"  - Narrative spans {len(all_event_ids)} events from {first_event.title} to {last_event.title}.")
            parts.append(
                f"The narrative spans {len(all_event_ids)} events, "
                f"beginning with '{first_event.title}' and concluding with '{last_event.title}'."
            )
        
        # 3. Key moments (first/last event titles)
        detail_count = max_events_detail // 2
        key_moments = []
        
        for i, event_id in enumerate(all_event_ids[:detail_count]):
            event = graph.get_event(event_id)
            if event:
                key_moments.append(f"Event {event_id}: {event.title}")
        
        if len(all_event_ids) > max_events_detail:
            key_moments.append("...")
        
        for i, event_id in enumerate(all_event_ids[-detail_count:]):
            event = graph.get_event(event_id)
            if event:
                key_moments.append(f"Event {event_id}: {event.title}")
        
        if key_moments:
            parts.append("")
            parts.append("**Key Events:**")
            parts.extend([f"- {m}" for m in key_moments])
        
        return "\n".join(parts)
    
    def generate_summary(
        self,
        graph: VideoEventGraph,
        max_events_sample: int = 30,
        use_llm: bool = True,
        allow_fallback: bool = True
    ) -> str:
        """
        Generate a natural, fluent video summary with the LLM.
        
        Strategy:
        1. Sample key events
        2. Collect core entity information
        3. Call the LLM to write a narrative summary
        
        Args:
            graph: video event graph
            max_events_sample: maximum number of sampled events
            use_llm: whether to use the LLM (False returns a simple template summary)
            allow_fallback: if False, LLM failure / empty output raises instead of
                falling back to the template summary
        
        Returns:
            overall video summary (English prose paragraphs)
        """
        if not use_llm or not self.llm:
            # Fall back to the simple summary
            all_event_ids = sorted(graph.events.keys())
            sampled = self._sample_events(all_event_ids, max_events_sample)
            return self._generate_fallback_summary(graph, sampled)
        
        # 1. Sample events
        all_event_ids = sorted(graph.events.keys())
        sampled_events = self._sample_events(all_event_ids, max_events_sample)
        
        # 2. Build the prompt
        prompt = self._build_narrative_summary_prompt(graph, sampled_events)
        
        # 3. Call the LLM
        messages = [
            {
                "role": "system",
                "content": "You are a video analysis expert. Generate natural, flowing narrative summaries of videos. Write in complete, coherent paragraphs without lists or bullet points."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
        
        try:
            summary = self.llm.call(
                messages=messages,
                temperature=0.0,
                enable_thinking=False,
                max_tokens=1000
            )
            
            summary = summary.strip()
            if not summary and not allow_fallback:
                raise RuntimeError("LLM returned an empty video summary")
            return summary
            
        except Exception as e:
            if not allow_fallback:
                # Benchmark construction must not silently fall back to the template summary
                raise
            print(f"Warning: LLM generation failed: {e}")
            # Fall back to the simple summary
            return self._generate_fallback_summary(graph, sampled_events)
    
    def _build_narrative_summary_prompt(
        self,
        graph: VideoEventGraph,
        sampled_events: List[int]
    ) -> str:
        """Build the prompt for the narrative summary."""
        lines = [
            "Generate a natural, flowing narrative summary (300-500 words) of this video.",
            "",
            "**Requirements:**",
            "- Write as a coherent story in 2-3 paragraphs",
            "- Focus on the main storyline and key developments",
            "- Mention important characters/entities naturally",
            "- NO bullet points, NO event lists, NO time markers",
            "- Use smooth transitions between ideas",
            "- Keep it engaging and informative",
            ""
        ]
        
        # Add core entities
        top_entities = sorted(
            graph.core_entities.items(),
            key=lambda x: x[1].importance_score,
            reverse=True
        )[:8]
        
        if top_entities:
            lines.append("**Main Characters/Entities:**")
            entity_names = [name for name, _ in top_entities]
            lines.append(", ".join(entity_names))
            lines.append("")
        
        # Add event titles (without IDs)
        lines.append("**Key Moments to Cover:**")
        for event_id in sampled_events:
            event = graph.get_event(event_id)
            if event:
                lines.append(f"- {event.title}")
        lines.append("")
        
        lines.append("Write a natural narrative summary:")
        
        return "\n".join(lines)
    
    def _sample_events(
        self,
        all_event_ids: List[int],
        max_sample: int
    ) -> List[int]:
        """
        Sample events.
        Strategy: first/last events + uniform sampling of the middle.
        """
        if len(all_event_ids) <= max_sample:
            return all_event_ids
        
        sampled = []
        
        # 1. Up to 5 events from each end
        head_count = min(5, len(all_event_ids) // 4)
        tail_count = min(5, len(all_event_ids) // 4)
        
        sampled.extend(all_event_ids[:head_count])
        sampled.extend(all_event_ids[-tail_count:])
        
        # 2. Uniform sampling of the middle
        middle_ids = all_event_ids[head_count:-tail_count]
        remaining = max_sample - len(sampled)
        
        if remaining > 0 and middle_ids:
            step = max(1, len(middle_ids) // remaining)
            sampled.extend(middle_ids[::step][:remaining])
        
        return sorted(set(sampled))
    
    def _build_summary_prompt(
        self,
        graph: VideoEventGraph,
        sampled_events: List[int]
    ) -> str:
        """Build the summary-generation prompt."""
        lines = [
            "Please generate a concise summary (300-500 characters) of this video based on the following key events:",
            ""
        ]
        
        # Add core entity information
        top_entities = sorted(
            graph.core_entities.items(),
            key=lambda x: x[1].importance_score,
            reverse=True
        )[:10]
        
        lines.append("**Key Entities:**")
        for entity_name, entity in top_entities:
            lines.append(f"- {entity_name} (importance: {entity.importance_score:.2f})")
        lines.append("")
        
        # Add sampled events
        lines.append("**Key Events:**")
        for event_id in sampled_events:
            event = graph.get_event(event_id)
            if event:
                lines.append(f"Event {event_id}: {event.title} ({event.start:.1f}s-{event.end:.1f}s)")
        lines.append("")
        
        lines.append("**Requirements:**")
        lines.append("- Focus on the main storyline and key developments")
        lines.append("- Mention the most important entities and their actions")
        lines.append("- Keep it concise (300-500 characters)")
        lines.append("- Use English")
        
        return "\n".join(lines)
    
    def _generate_fallback_summary(
        self,
        graph: VideoEventGraph,
        sampled_events: List[int]
    ) -> str:
        """
        Build a fallback summary (no LLM)
        from event titles and core entities.
        """
        # Core entities
        top_entities = sorted(
            graph.core_entities.items(),
            key=lambda x: x[1].importance_score,
            reverse=True
        )[:5]
        
        entity_names = [name for name, _ in top_entities]
        
        # Use the first event title as the topic
        first_event = graph.get_event(sampled_events[0]) if sampled_events else None
        last_event = graph.get_event(sampled_events[-1]) if sampled_events else None
        
        if first_event and last_event:
            summary = (
                f"A video covering {len(sampled_events)} key events. "
                f"Main entities: {', '.join(entity_names[:3])}. "
                f"Starting from '{first_event.title}' and ending with '{last_event.title}'."
            )
        else:
            summary = f"A video with key entities: {', '.join(entity_names[:3])}."
        
        return summary
    
    def generate_from_file(self, summary_file: str) -> str:
        """
        Load a summary from a file.
        
        Args:
            summary_file: summary file path (txt)
        
        Returns:
            summary text
        """
        try:
            with open(summary_file, 'r', encoding='utf-8') as f:
                return f.read().strip()
        except Exception as e:
            print(f"Warning: Failed to load summary from {summary_file}: {e}")
            return ""


def generate_video_summary(
    graph: VideoEventGraph,
    event_analysis_file: Optional[str] = None,
    llm: Optional[LLMInterface] = None,
    summary_file: Optional[str] = None,
    enhance: bool = True
) -> str:
    """
    Convenience helper: generate a video summary.
    
    Priority:
    1. overall_narrative from event_analysis_file (recommended)
    2. summary_file
    3. automatic summary from the event graph
    4. LLM generation (requires llm)
    
    Args:
        graph: video event graph
        event_analysis_file: event_analysis JSON path
        llm: LLM interface (optional)
        summary_file: standalone summary file path (optional)
        enhance: whether to enhance the summary (add more detail)
    
    Returns:
        video summary
    """
    generator = VideoSummaryGenerator(llm)
    
    # Priority 1: event_analysis file
    if event_analysis_file and Path(event_analysis_file).exists():
        print(f"Loading summary from event_analysis: {event_analysis_file}")
        summary = generator.generate_from_event_analysis(
            event_analysis_file,
            graph,
            enhance=enhance
        )
        if summary:
            return summary
    
    # Priority 2: standalone summary file
    if summary_file and Path(summary_file).exists():
        print(f"Loading summary from file: {summary_file}")
        summary = generator.generate_from_file(summary_file)
        if summary:
            return summary
    
    # Priority 3: automatic summary from the event graph
    print("Generating summary from event graph")
    return generator.generate_from_events(graph)


if __name__ == "__main__":
    # Summary smoke test.
    # Usage: python video_summary.py <key_triples_dir> <event_analysis_json>
    import sys
    from data_loader import VideoEventGraph
    
    print("="*60)
    print("Testing video summary generation")
    print("="*60)
    
    # Load data
    data_dir = sys.argv[1]
    graph = VideoEventGraph.load_from_directory(data_dir)
    
    # Option 1: load from event_analysis and enhance
    print("\nOption 1: from event_analysis (enhanced)")
    print("-"*60)
    event_analysis_file = sys.argv[2]
    summary1 = generate_video_summary(
        graph,
        event_analysis_file=event_analysis_file,
        enhance=True
    )
    print(summary1)
    print(f"\nLength: {len(summary1)} chars")
    
    # Option 2: basic version (not enhanced)
    print("\nOption 2: from event_analysis (basic)")
    print("-"*60)
    summary2 = generate_video_summary(
        graph,
        event_analysis_file=event_analysis_file,
        enhance=False
    )
    print(summary2)
    print(f"\nLength: {len(summary2)} chars")
    
    # Option 3: automatic summary from the event graph
    print("\nOption 3: automatic from the event graph")
    print("-"*60)
    summary3 = generate_video_summary(graph)
    print(summary3)
    print(f"\nLength: {len(summary3)} chars")

