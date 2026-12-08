"""
LLM prompt builders and parsers.

Implements Chapter 12 of the design doc: LLM prompt design.
- Policy prompt: decides exploration actions and dialogue control
- Judge prompt: evaluates the quality of generated dialogues
"""

import json
from typing import Dict, List, Optional, Tuple
from data_structures import ExplorationState, NodeID, Action, ActionType, DialogueAction
from data_loader import VideoEventGraph
from subgraph_extractor import extract_k_hop_subgraph, compute_delta_facts, format_subgraph_for_prompt


class PolicyPromptBuilder:
    """
    Policy prompt builder.
    Builds the complete prompt for the LLM policy.
    """
    
    def __init__(self, graph: VideoEventGraph):
        self.graph = graph
        self.system_prompt = self._build_system_prompt()
    
    def _build_system_prompt(self) -> str:
        """Build the system prompt (fixed part)."""
        return """You are a video event exploration agent. Your task is to navigate the video event graph and generate natural dialogue based on event descriptions.

**Core Principles:**
1. **Event descriptions are the SOLE source of QA content** - Understand video content based on event descriptions
2. **Entities are only exploration paths/clues** - They help navigate, but are not mandatory QA content
3. **Questions and answers need not mention current entity** - Use natural language, pronouns and references are fine
4. **Reference dialogue history for coherence** - Avoid repetition, form complete narrative
5. **Strictly follow dialogue plan** - The plan specifies target length and narrative direction

**Exploration Rules:**
1. MOVE - Move to adjacent entities within current event
2. JUMP - If current entity is core, can jump to other events
3. BACKTRACK - Backtrack to explore other paths from same parent
4. When discovering valuable new information, choose ASK to generate QA turn
5. **When reaching planned length or dialogue is complete, MUST choose STOP**

**When to STOP (Mandatory Conditions):**
STOP is mandatory when ANY of the following is met:
1. **Reached planned optimal_length** - This is a hard requirement, do not exceed
2. **Reached 10 dialogue turns** - System limit
3. Dialogue has covered all key topics specified in plan
4. No meaningful new information and narrative is complete

**Plan Constraints (Must Obey):**
- **optimal_length is a target, not a suggestion** - MUST STOP after reaching it
- **overall_narrative defines what should be covered** - Exploration and ASK should focus on these topics
- Don't stop too early (before target length) or extend too long (beyond target length)

**Important Constraints:**
- Generated answers can only use event information from BEFORE or AT ask_time
- Answers must be based on triple facts, no fabrication
- Dialogue should be natural and fluent
- **Natural Language Style**:
  * DO NOT mention event IDs (like "Event 19", "Event 47") in questions or answers
  * DO NOT mention timestamps or time points (like "at 678s", "23:15") in questions or answers
  * Use natural descriptive phrases instead (e.g., "early in the match", "in the first half", "moments later")
  * Write as if having a natural conversation about a match you're watching together

**Output Format:**
{
  "top_k_actions": [
    {
      "exploration_action": "MOVE" or "JUMP" or "BACKTRACK",
      "action_target": "target node or event ID",
      "dialogue_action": "ASK" or "CONTINUE" or "STOP",
      "action_score": 0.0 to 1.0,
      
      // Only fill when dialogue_action="ASK"
      "user_question": "...",
      "assistant_answer": "...",
      "used_fact_ids": [...]
    }
  ]
}

**⭐ Quality Scoring Criteria (Generate HIGH-QUALITY QA):**
Your generated QA will be evaluated on 4 dimensions (0-5 or 0-10 scale):

S1. **Mainline Value** (Important Item ×2): How well it helps understand the main storyline
   - Focus on key events, turning points, and important developments
   - Avoid tangential details or obvious facts
   
S2. **Coherence** (Important Item ×2): Logical flow, interactivity, and narrative coherence
   - Questions should build on prior answers naturally
   - Smooth transitions between turns
   - Later turns should reference and extend earlier content
   - Form an interconnected story, not isolated Q&A pairs
   
S3. **Informativeness** (Regular Item ×1): Information depth + question diversity
   - Provide rich, novel insights with substantial depth
   - Ask varied question types covering multiple topics/entities
   - **CRITICAL: Heavily penalize repetitive questions**
   - Avoid semantically similar questions
   
S4. **Naturalness** (Regular Item ×1): Natural language flow
   - Use human-like conversation style
   - Avoid template-driven or mechanical language
   - Pronouns and natural references are encouraged

**To maximize scores:**
- Ask insightful questions about key storyline moments (improves S1, S2)
- Build each question on previous answers (improves S2, S3)
- Vary question types and topics (improves S3)
- Use natural, conversational language (improves S4)
- **Never ask repetitive or semantically similar questions** (critical for S3)

**Exploration Strategy (Important):**
- Before ASK, use CONTINUE/MOVE to explore and gather more facts
- Recommend exploring at least 2-3 nodes before each ASK to accumulate sufficient information delta
- Choose ASK when Information Delta shows rich new facts

**dialogue_action Meaning:**
- ASK: Generate QA turn (only after collecting sufficient facts)
- CONTINUE: Explore only, no dialogue (gather more context)
- **STOP: Dialogue is complete or reached plan target - this is a mandatory stop command**
"""
    
    def build_prompt(
        self,
        state: ExplorationState,
        subgraph: dict,
        delta_info: dict,
        move_candidates: List[Tuple[NodeID, str]],
        jump_candidates: Optional[Dict[str, List]] = None,
        visit_counts: Optional[Dict[str, int]] = None,
        can_backtrack: bool = True,
        max_dialogue_context: int = 3,
        ask_marks: Optional[List] = None,
        error_feedback: Optional[str] = None,
        dialogue_plan: Optional[Dict] = None,
        video_summary: Optional[str] = None,
        high_importance_unvisited_events: Optional[List[Dict]] = None
    ) -> str:
        """
        Build the complete policy prompt.
        
        Args:
            state: Current exploration state
            subgraph: k-hop subgraph
            delta_info: Information-delta statistics
            move_candidates: List of MOVE candidates
            jump_candidates: Dict of JUMP candidates
            can_backtrack: Whether backtracking is possible
            max_dialogue_context: Maximum number of recent dialogue turns to show
            ask_marks: Nodes already marked with ASK in this rollout
            error_feedback: Error feedback from the previous action (used for retries)
        
        Returns:
            Complete prompt text
        """
        event = self.graph.get_event(state.current_event)
        if not event:
            return ""
        
        # Build the user prompt
        user_prompt_parts = []
        
        # 0. Error feedback (if any)
        if error_feedback:
            user_prompt_parts.append("\u3010⚠️ Previous Action Error\u3011")
            user_prompt_parts.append(f"Your last action was invalid: {error_feedback}")
            user_prompt_parts.append("Please choose a different valid action.")
            user_prompt_parts.append("")
        
        # 1. Current state
        user_prompt_parts.append("\u3010Current State\u3011")
        if video_summary:
            user_prompt_parts.append(f"Video Background: {video_summary}")
        user_prompt_parts.append(f"Event: Event {state.current_event} \"{event.title}\"")
        user_prompt_parts.append(f"  Time: {event.start:.1f}s - {event.end:.1f}s")
        user_prompt_parts.append(f"Current Node: {state.current_node}")
        user_prompt_parts.append(f"Latest Event Explored: Event {state.t_seen}")
        user_prompt_parts.append(f"Dialogue Turns: {state.ask_count}/10")
        
        # Add the visited path
        if state.forward_stack:
            path_str = " -> ".join([str(node) for node in state.forward_stack])
            user_prompt_parts.append(f"Exploration Path: {path_str}")
        
        # Add the ASK-marked positions of this rollout (if provided)
        if ask_marks:
            ask_positions = ", ".join([str(node) for node in ask_marks])
            user_prompt_parts.append(f"ASK marks in current rollout ({len(ask_marks)}): {ask_positions}")
            remaining_asks = 10 - state.ask_count - len(ask_marks)
            user_prompt_parts.append(f"Remaining ASK quota: {remaining_asks}/10")
        else:
            user_prompt_parts.append(f"ASK marks in current rollout: (none yet)")
        
        user_prompt_parts.append("")
        
        # 2. Previously visited events (concise summaries)
        if len(state.forward_stack) > 1:
            user_prompt_parts.append("\u3010Exploration History\u3011(Event Summaries)")
            visited_events = set()
            for node in state.forward_stack:
                if node.event_id not in visited_events:
                    visited_events.add(node.event_id)
                    evt = self.graph.get_event(node.event_id)
                    if evt:
                        summary = evt.summary if evt.summary else evt.title  # No truncation
                        user_prompt_parts.append(f"Event {node.event_id}: {summary}")
            user_prompt_parts.append("")
        
        # 3. Full description of the current event (main content source)
        user_prompt_parts.append("\u3010Current Event - COMPLETE DESCRIPTION\u3011")
        user_prompt_parts.append("⭐ **This is the PRIMARY source for QA content**")
        user_prompt_parts.append(f"Event {state.current_event}: \"{event.title}\"")
        user_prompt_parts.append(event.description if event.description else "(No detailed description)")
        user_prompt_parts.append("")
        
        # 4. Current exploration position (navigation clue only)
        user_prompt_parts.append("\u3010Current Exploration Position\u3011(Navigation Clue Only)")
        user_prompt_parts.append(f"Entity: {state.current_node.entity}")
        user_prompt_parts.append("⚠️ Note: The entity is a navigation clue. QA content should be based on event description above, not necessarily about this entity.")
        user_prompt_parts.append("")
        
        # 5. Optional support: triples from the 2-hop subgraph
        user_prompt_parts.append("\u3010Optional Support Facts\u3011(2-hop Subgraph Triples)")
        user_prompt_parts.append("These are OPTIONAL supporting evidence, not mandatory content:")
        user_prompt_parts.append(format_subgraph_for_prompt(subgraph))
        user_prompt_parts.append("")
        
        # 6. Dialogue history (complete) - the policy needs the generated dialogue to decide
        if state.dialogue:
            user_prompt_parts.append(f"\u3010Dialogue History\u3011")
            user_prompt_parts.append(f"Total turns generated so far: {len(state.dialogue)}/10")
            user_prompt_parts.append("⭐ These are already generated. Use this to avoid repetition and maintain coherence")
            user_prompt_parts.append("")
            
            # Show all dialogue turns (no truncation)
            user_prompt_parts.append(f"All {len(state.dialogue)} turns:")
            for i, ((question, answer), ask_time) in enumerate(zip(state.dialogue, state.ask_times), start=1):
                user_prompt_parts.append(f"[Turn {i}] (at Event time {ask_time:.1f}s)")
                user_prompt_parts.append(f"Q: {question}")
                user_prompt_parts.append(f"A: {answer}")
                user_prompt_parts.append("")
        else:
            user_prompt_parts.append("\u3010Dialogue History\u3011")
            user_prompt_parts.append("No dialogue yet - first exploration")
            user_prompt_parts.append("")
        
        # 7.5. Dialogue Plan (if available)
        if dialogue_plan:
            user_prompt_parts.append("\u3010⭐ Dialogue Plan & Progress - MANDATORY GUIDANCE ⭐\u3011")
            optimal_length = dialogue_plan.get('optimal_length', 10)
            narrative = dialogue_plan.get('overall_narrative', '')
            
            # Display progress
            current_turns = len(state.dialogue)
            user_prompt_parts.append(f"**Progress Tracker:** {current_turns} / {optimal_length} turns completed")
            
            if current_turns >= optimal_length:
                user_prompt_parts.append("**⚠️ CRITICAL: Goal length reached - MUST use dialogue_action='STOP' now!**")
                user_prompt_parts.append("**You have completed the planned dialogue. Do NOT continue beyond this point.**")
            elif current_turns == optimal_length - 1:
                user_prompt_parts.append(f"**⚠️ IMPORTANT: This should be the LAST turn (Turn {optimal_length}).**")
                user_prompt_parts.append(f"**After this ASK, you MUST STOP at the next decision.**")
            else:
                remaining = optimal_length - current_turns
                user_prompt_parts.append(f"**Target:** Need {remaining} more meaningful turns to reach goal of {optimal_length}.")
                user_prompt_parts.append(f"**Pace yourself:** Don't rush or delay, distribute content evenly across remaining turns.")
                
            if narrative:
                user_prompt_parts.append(f"\n**Narrative Direction (FOLLOW THIS):**")
                user_prompt_parts.append(f"  {narrative}")
                user_prompt_parts.append(f"\n**Your exploration and ASK decisions must align with this narrative plan.**")
            
            # Display suggested topics (if available)
            if dialogue_plan.get('turns'):
                user_prompt_parts.append("\n**Suggested Topics for Future Turns:**")
                for turn_plan in dialogue_plan['turns'][:5]:  # Show top 5
                    turn_num = turn_plan.get('turn', '?')
                    if turn_num > current_turns:  # Only show future turns
                        topic = turn_plan.get('topic', '')
                        user_prompt_parts.append(f"  • Turn {turn_num}: {topic}")
            
            user_prompt_parts.append("")

        # 7.6 High-importance unvisited events (exploration guidance) -- disabled to avoid being too forced
        # if high_importance_unvisited_events:
        #     user_prompt_parts.append("\u3010Critical Unvisited Events\u3011(Mainline Coverage)")
        #     user_prompt_parts.append("The following important events have NOT been visited yet. JUMPing to them can improve mainline coverage (S1):")
        #     for evt in high_importance_unvisited_events[:5]:
        #         user_prompt_parts.append(f"- Event {evt['event_id']} [importance={evt['importance']:.2f}]: {evt['title']}")
        #     user_prompt_parts.append("")

        
        # 8. Information delta
        user_prompt_parts.append("\u3010Information Delta\u3011")
        user_prompt_parts.append(f"- Used facts count: {delta_info['exposed_facts_count']}")
        user_prompt_parts.append(f"- New facts in current range: {delta_info['delta_size']}")
        if delta_info['sample_facts']:
            user_prompt_parts.append("- Sample new facts:")
            for i, fact in enumerate(delta_info['sample_facts'][:3], 1):
                user_prompt_parts.append(f"  {i}. {fact}")
        else:
            user_prompt_parts.append("- (No new facts)")
        user_prompt_parts.append("")
        
        # 9. Available actions
        user_prompt_parts.append("\u3010Available Actions\u3011")
        user_prompt_parts.append("⚠️ IMPORTANT: You MUST choose from the candidates below. Do NOT create new targets.")
        user_prompt_parts.append("")
        user_prompt_parts.append("💡 Event Importance Scores:")
        user_prompt_parts.append("   Each JUMP event has an importance score (0.0-1.0) indicating its relevance to the main storyline.")
        user_prompt_parts.append("   Higher scores (0.7+) = Critical mainline moments that should be prioritized for exploration.")
        user_prompt_parts.append("   This helps you generate dialogues focused on key events, improving mainline coverage quality.")
        user_prompt_parts.append("")
        
        # MOVE candidates
        # MOVE candidates
        if move_candidates:
            user_prompt_parts.append("1. MOVE candidates (within current event ONLY):")
            
            # Helper to find context (current entity <-> target entity)
            current_evt = self.graph.get_event(state.current_event)
            curr_ent = state.current_node.entity
            
            for target, relation in move_candidates[:10]:
                vc = visit_counts.get(str(target), 0) if visit_counts else 0
                
                # Find supporting triple for context
                context_str = ""
                if current_evt:
                    for t in current_evt.triples:
                        if (t.subject == curr_ent and t.object == target.entity) or \
                           (t.subject == target.entity and t.object == curr_ent):
                            context_str = f" | Context: <{t.subject} -- {t.relation} -- {t.object}>"
                            break
                            
                user_prompt_parts.append(f"   -> {target.entity}@E{target.event_id}{context_str} [Visited {vc} times]")
        else:
            user_prompt_parts.append("1. MOVE candidates: (None)")
        
        # JUMP candidates (with event summaries)
        if jump_candidates and (jump_candidates.get('backward') or jump_candidates.get('forward')):
            user_prompt_parts.append("2. JUMP candidates (with event context):")
            if jump_candidates.get('backward'):
                user_prompt_parts.append("   Backward (past events):")
                for eid in jump_candidates['backward'][:5]:
                    target_node = NodeID(state.current_node.entity, eid)
                    vc = visit_counts.get(str(target_node), 0) if visit_counts else 0
                    evt = self.graph.get_event(eid)
                    if evt and (evt.summary or evt.title):
                        summary = evt.summary if evt.summary else evt.title
                        # Show the importance score
                        importance = getattr(evt, 'importance_score', 0.5)
                        user_prompt_parts.append(f"   → E{eid} [importance={importance:.2f}] (V:{vc}): {summary}")
                    else:
                        user_prompt_parts.append(f"   → E{eid} (V:{vc})")
            if jump_candidates.get('forward'):
                user_prompt_parts.append("   Forward (future events):")
                for eid in jump_candidates['forward'][:10]:  # Show 10
                    target_node = NodeID(state.current_node.entity, eid)
                    vc = visit_counts.get(str(target_node), 0) if visit_counts else 0
                    evt = self.graph.get_event(eid)
                    if evt and (evt.summary or evt.title):
                        summary = evt.summary if evt.summary else evt.title
                        # Show the importance score
                        importance = getattr(evt, 'importance_score', 0.5)
                        user_prompt_parts.append(f"   → E{eid} [importance={importance:.2f}] (V:{vc}): {summary}")
                    else:
                        user_prompt_parts.append(f"   → E{eid} (V:{vc})")
        else:
            user_prompt_parts.append("2. JUMP candidates: (Current entity is not core, or no candidates)")
        
        # BACKTRACK
        user_prompt_parts.append(f"3. BACKTRACK: {'Available' if can_backtrack else 'Not available'}")
        if can_backtrack and state.forward_stack:
            parent_node = state.forward_stack[-2] if len(state.forward_stack) > 1 else None
            if parent_node:
                user_prompt_parts.append(f"   (Backtracks to parent: {parent_node}, then explores its other neighbors)")
        user_prompt_parts.append("")
        
        # 7. Dialogue action decision guidance
        user_prompt_parts.append("\u3010Dialogue Action Decision\u3011")
        user_prompt_parts.append("For each candidate action, choose dialogue_action:")
        user_prompt_parts.append("  • ASK: Generate Q&A if this reveals valuable new information")
        user_prompt_parts.append("  • CONTINUE: Just explore (no Q&A) to gather context")
        user_prompt_parts.append("  • STOP: The dialogue is complete")
        user_prompt_parts.append("")
        
        # Provide completeness-assessment guidance
        user_prompt_parts.append("**Evaluate Dialogue Completeness:**")
        
        # Analyze completeness based on the existing dialogue
        if state.ask_count == 0:
            user_prompt_parts.append("  • No dialogue yet - continue exploring and asking")
        elif state.ask_count >= 8:
            # 8+ turns: force STOP
            user_prompt_parts.append(f"  ⚠️ Current dialogue: {state.ask_count} turns - MAXIMUM REACHED")
            user_prompt_parts.append("  **You MUST choose STOP.** The dialogue is complete.")
            user_prompt_parts.append("  Any continuation would be redundant.")
        elif state.ask_count >= 6:
            # 6-7 turns: strongly suggest STOP
            user_prompt_parts.append(f"  ⚠️ Current dialogue: {state.ask_count} turns - STRONGLY CONSIDER STOP")
            user_prompt_parts.append("")
            user_prompt_parts.append("  **STOP is the preferred choice.** Only continue if:")
            user_prompt_parts.append("  - There is a CRITICAL missing element in the story")
            user_prompt_parts.append("  - NOT just adding minor details")
            user_prompt_parts.append("")
            user_prompt_parts.append("  → Most likely: Choose **STOP**")
        elif state.ask_count >= 4:
            # 4-5 turns: stricter completeness check
            user_prompt_parts.append(f"  Current dialogue: {state.ask_count} turns")
            user_prompt_parts.append("")
            user_prompt_parts.append("  **Quality-Based STOP Check:**")
            user_prompt_parts.append("  1. Does the dialogue tell a complete mini-story?")
            user_prompt_parts.append("     (Beginning → Development → Closure)")
            user_prompt_parts.append("  2. Are the last 2 questions adding NEW meaningful value?")
            user_prompt_parts.append("     (Not just expanding minor details)")
            user_prompt_parts.append("  3. If you STOP now, would it feel natural and complete?")
            user_prompt_parts.append("     (No abrupt ending)")
            user_prompt_parts.append("")
            user_prompt_parts.append("  → If YES to all 3: **Choose STOP**")
            user_prompt_parts.append("  → If NO to any: Continue asking valuable questions")
        else:
            # 1-3 turns: encourage continuing
            user_prompt_parts.append(f"  Current dialogue: {state.ask_count} turns - still building context")
            user_prompt_parts.append("  • Continue asking to develop the narrative")
        
        user_prompt_parts.append("")
        
        # Give advice based on new information
        user_prompt_parts.append("**New Information Available:**")
        if delta_info['delta_size'] >= 5:
            user_prompt_parts.append(f"  • {delta_info['delta_size']} new facts - potentially valuable for ASK")
        elif delta_info['delta_size'] == 0:
            user_prompt_parts.append("  • No new facts available")
            if state.ask_count >= 4:
                user_prompt_parts.append("  → Combined with 4+ turns, STOP is recommended")
            else:
                user_prompt_parts.append("  → Consider exploring different entities/events")
        else:
            user_prompt_parts.append(f"  • {delta_info['delta_size']} new facts - evaluate if they're essential")
        
        if state.ask_count >= 10:
            user_prompt_parts.append("")
            user_prompt_parts.append("  ⚠️ **Maximum limit reached - MUST choose STOP**")
        
        user_prompt_parts.append("")
        
        # 8. Output requirements
        user_prompt_parts.append("\u3010Output Requirements\u3011")
        user_prompt_parts.append("**CRITICAL:** Every candidate MUST have dialogue_action specified.")
        user_prompt_parts.append("**REMINDER:** At 5+ turns, default to dialogue_action='STOP' unless strong justification.")
        user_prompt_parts.append("Output in strict JSON format.")
        
        return "\n".join(user_prompt_parts)
    
    def format_for_llm(self, user_prompt: str) -> List[Dict[str, str]]:
        """
        Format as the message list for an LLM API.
        
        Returns:
            Message list [{"role": "system", "content": ...}, {"role": "user", "content": ...}]
        """
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    
    @staticmethod
    def parse_policy_response(response_text: str) -> Dict:
        """
        Parse the policy LLM's JSON response.
        
        Args:
            response_text: Text returned by the LLM
        
        Returns:
            Dict containing exploration_action, action_target, dialogue_decision, etc.
        
        Raises:
            ValueError: If parsing fails or the format is invalid
        """
        import json
        import re
        
        try:
            # Try to extract the JSON part (the LLM sometimes adds extra text before/after it)
            json_match = re.search(r'\{[\s\S]*\}', response_text)
            if json_match:
                json_str = json_match.group(0)
            else:
                json_str = response_text
            
            # Parse JSON
            result = json.loads(json_str)
            
            # Validate required fields
            required_fields = ['exploration_action', 'dialogue_decision']
            # Note: newer versions may use action_score; handled for compatibility here
            return result
            
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON: {e}\nResponse: {response_text[:200]}")
        except Exception as e:
            raise ValueError(f"Invalid policy response: {e}\nResponse: {response_text[:200]}")


class JudgePromptBuilder:
    """
    Judge prompt builder.
    Builds the evaluation prompt for the LLM judge.
    """
    
    def __init__(self, graph: VideoEventGraph, global_summary: str = ""):
        self.graph = graph
        self.global_summary = global_summary or "FIFA World Cup 2022 Final: Argentina vs France"
        self.system_prompt = self._build_system_prompt()
    
    def _build_system_prompt(self) -> str:
        """Build the system prompt."""
        return """You are a dialogue quality assessment expert. Your task is to evaluate the quality of streaming multi-turn dialogues.

**Evaluation Dimensions:**

1. **Gate Checks** (Hard threshold, total score = 0 if any fails):
   - G1 Streaming Compliance: Answers must not use future event information
     * Check each answer only uses facts from events BEFORE or AT the ask_time
     * Reject if any answer reveals future events
   
   - G2 Video Grounding & Evidence: Answers MUST be grounded in video content and triples
     * **Critical**: Answers must cite specific video facts/triples, NOT rely on common knowledge
     * Example FAIL: "Messi is a great player" (common knowledge)
     * Example PASS: "Messi scored a penalty at 23:15 in the video" (video-specific)
     * Check if answer content can be verified from the provided used_facts
     * Reject if answer is generic/commonsense without video evidence
   
   - G3 Structural Usability: No serious off-topic or empty responses
     * Each Q&A pair should be meaningful and on-topic
     * No vague or evasive answers

2. **Scoring Dimensions** (0-5 points):
   - S1 Mainline Value (×2): Contribution to understanding main story
     * 5: Critical events and key moments
     * 3: Relevant but not central
     * 1: Tangential details
   
   - S2 Coherence & Logic (×2): Smooth transitions and reasoning
     * 5: Perfect logical flow between turns
     * 3: Generally coherent with minor gaps
     * 1: Disconnected or confusing
   
   - S3 Interactivity (×2): Real interaction, not monologue
     * 5: Dynamic back-and-forth with follow-ups
     * 3: Some interaction but limited depth
     * 1: One-sided information dump
   
   - S4 Naturalness (×1): Fluent natural language
     * 5: Completely natural conversation
     * 3: Understandable but slightly awkward
     * 1: Robotic or unnatural
   
   - S5 Informativeness & Depth (×1): New info explained deeply
     * 5: Rich details with explanations
     * 3: Basic info covered
     * 1: Superficial or repetitive
   
   - S6 Breadth & Coverage (×1): Useful cross-event coverage
     * 5: Covers multiple key events/aspects
     * 3: Focuses on 2-3 events
     * 1: Limited to single aspect
   
   - S7 Diversity (×1): Diverse questions and perspectives
     * 5: Multiple question types and angles
     * 3: Some variety
     * 1: Repetitive patterns
   
   - S8 Question Quality (×1): Effective questions guiding exploration
     * 5: Insightful questions revealing key info
     * 3: Reasonable but basic questions
     * 1: Vague or poorly formed questions

**Total Score Calculation:**
R = 2*(S1+S2+S3) + (S4+S5+S6+S7+S8)
R_norm = R / 55  (normalized to 0-1)

**Important Notes:**
- G2 is CRITICAL: Answers relying on common knowledge rather than video evidence should FAIL
- Check that answers reference specific video moments, not general facts
- Used facts list helps verify grounding

**Output Format:**
Strictly follow JSON format."""
    
    def build_prompt(
        self,
        state: ExplorationState,
        trajectory_summary: Optional[str] = None
    ) -> str:
        """
        Build the complete judge prompt.
        
        Args:
            state: Final state (with the complete dialogue)
            trajectory_summary: Trajectory summary (optional)
        
        Returns:
            Complete prompt text
        """
        if not state.dialogue:
            return ""
        
        # Pre-check: if any dialogue turn has no used_facts, mark it as failed directly
        has_grounding_issue = False
        failed_turns = []
        
        for k, (_, _, used_facts) in enumerate(
            zip(state.dialogue, state.ask_times, state.used_facts), 1
        ):
            if not used_facts or len(used_facts) == 0:
                has_grounding_issue = True
                failed_turns.append(k)
        
        prompt_parts = []
        
        # 1. Task description
        prompt_parts.append("\u3010Task\u3011Evaluate the following streaming multi-turn dialogue quality")
        prompt_parts.append("")
        
        # If there is a grounding problem, flag it up front
        if has_grounding_issue:
            prompt_parts.append("⚠️ **CRITICAL GROUNDING ISSUE DETECTED**")
            prompt_parts.append(f"The following turns have NO video facts used: {failed_turns}")
            prompt_parts.append("These turns rely on common knowledge rather than video content.")
            prompt_parts.append("G2_grounded MUST fail for this dialogue.")
            prompt_parts.append("")
        
        # 2. Video overview
        prompt_parts.append("\u3010Video Overview\u3011")
        prompt_parts.append(self.global_summary)
        prompt_parts.append("")
        
        # 3. Dialogue content
        prompt_parts.append(f"\u3010Dialogue Content\u3011(Total {len(state.dialogue)} turns)")
        prompt_parts.append("")
        
        for k, ((question, answer), ask_time, used_facts) in enumerate(
            zip(state.dialogue, state.ask_times, state.used_facts), 1
        ):
            prompt_parts.append(f"--- Turn {k} ---")
            prompt_parts.append(f"Ask Time: {ask_time:.1f}s (Event time in video)")
            
            prompt_parts.append(f"User: {question}")
            prompt_parts.append(f"Assistant: {answer}")
            
            # Show the triples used (important: used to check video grounding)
            if used_facts and len(used_facts) > 0:
                prompt_parts.append(f"Video Facts Used ({len(used_facts)} facts):")
                for fact_id in used_facts[:5]:  # Show the first 5
                    # Parse the fact_id format: "subject|relation|object@EventX"
                    prompt_parts.append(f"  - {fact_id}")
                if len(used_facts) > 5:
                    prompt_parts.append(f"  ... and {len(used_facts)-5} more facts")
            else:
                prompt_parts.append("⚠️ **CRITICAL**: NO VIDEO FACTS USED!")
                prompt_parts.append("This answer relies on common knowledge, NOT video content.")
                prompt_parts.append("G2_grounded MUST fail for this turn.")
            
            prompt_parts.append("")
        
        # 4. Trajectory summary (if any)
        if trajectory_summary:
            prompt_parts.append("\u3010Exploration Trajectory Summary\u3011")
            prompt_parts.append(trajectory_summary)
            prompt_parts.append("")
        
        # 5. Evaluation requirements
        prompt_parts.append("\u3010Evaluation Requirements\u3011")
        prompt_parts.append("Please output evaluation results strictly in the following JSON format:")
        prompt_parts.append("""
{
  "gate": {
    "G1_streaming": {"pass": true/false, "failed_rounds": [], "reason": ""},
    "G2_grounded": {"pass": true/false, "failed_rounds": [], "reason": ""},
    "G3_structure": {"pass": true/false, "reason": ""}
  },
  "scores": {
    "S1_mainline": {"score": 0-5, "reason": ""},
    "S2_coherence": {"score": 0-5, "reason": ""},
    "S3_interactivity": {"score": 0-5, "reason": ""},
    "S4_naturalness": {"score": 0-5, "reason": ""},
    "S5_informativeness": {"score": 0-5, "reason": ""},
    "S6_breadth": {"score": 0-5, "reason": ""},
    "S7_diversity": {"score": 0-5, "reason": ""},
    "S8_question_quality": {"score": 0-5, "reason": ""}
  },
  "final_reward": 0.0,
  "reward_normalized": 0.0,
  "notes": "Summary of strongest and weakest points"
}
""")
        
        return "\n".join(prompt_parts)
    
    def format_for_llm(self, user_prompt: str) -> List[Dict[str, str]]:
        """Format as the message list for an LLM API."""
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    
    @staticmethod
    def parse_judge_response(response_text: str) -> Dict:
        """
        Parse the judge's JSON response.
        
        Returns:
            Dict containing gate, scores, final_reward, etc.
        """
        try:
            # Try to parse JSON directly
            result = json.loads(response_text)
            
            # Compute the total score (if not provided)
            if 'final_reward' not in result or result['final_reward'] == 0:
                scores = result.get('scores', {})
                total = 0
                
                # Items with weight x2
                for key in ['S1_mainline', 'S2_coherence', 'S3_interactivity']:
                    total += 2 * scores.get(key, {}).get('score', 0)
                
                # Items with weight x1
                for key in ['S4_naturalness', 'S5_informativeness', 'S6_breadth', 
                           'S7_diversity', 'S8_question_quality']:
                    total += scores.get(key, {}).get('score', 0)
                
                result['final_reward'] = total
                result['reward_normalized'] = total / 55.0
            
            # Check the gates
            gate_passed = all(
                result.get('gate', {}).get(gate_key, {}).get('pass', False)
                for gate_key in ['G1_streaming', 'G2_grounded', 'G3_structure']
            )
            
            if not gate_passed:
                result['final_reward'] = 0
                result['reward_normalized'] = 0.0
            
            return result
            
        except json.JSONDecodeError as e:
            print(f"Warning: failed to parse judge response: {e}")
            return {
                "gate": {"G1_streaming": {"pass": False}, "G2_grounded": {"pass": False}, 
                        "G3_structure": {"pass": False}},
                "scores": {},
                "final_reward": 0,
                "reward_normalized": 0.0,
                "notes": f"Parsing failed: {str(e)}"
            }


if __name__ == "__main__":
    # Test prompt construction
    import sys
    from data_loader import VideoEventGraph
    from data_structures import NodeID, ExplorationState
    from subgraph_extractor import extract_k_hop_subgraph, compute_delta_facts
    
    print("="*60)
    print("Testing policy prompt construction")
    print("="*60)
    
    # Load data (path to a KG output directory, given on the command line)
    if len(sys.argv) < 2:
        sys.exit("Usage: python llm_prompts.py <kg_data_dir>")
    data_dir = sys.argv[1]
    graph = VideoEventGraph.load_from_directory(data_dir)
    
    # Create a test state
    start_node = NodeID("Argentina", 1)
    state = ExplorationState(
        current_node=start_node,
        current_event=1,
        t_seen=1
    )
    
    # Extract the subgraph
    subgraph = extract_k_hop_subgraph(graph, start_node, k=2, max_triples=20)
    delta_info = compute_delta_facts(subgraph, state.facts_exposed)
    
    # Get candidate actions
    move_candidates = graph.get_move_candidates(start_node, max_count=10)
    jump_candidates = graph.get_jump_candidates("Argentina", 1)
    
    # Build the prompt
    builder = PolicyPromptBuilder(graph)
    prompt = builder.build_prompt(
        state=state,
        subgraph=subgraph,
        delta_info=delta_info,
        move_candidates=move_candidates,
        jump_candidates=jump_candidates,
        can_backtrack=False
    )
    
    print(prompt)
    print("\n" + "="*60)
    print("Prompt length:", len(prompt), "characters")
    print("="*60)

