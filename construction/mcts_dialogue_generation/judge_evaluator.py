"""
Complete 8-dimension Judge evaluator (after merging S6 and S7).

Scoring scheme:
- 3 gate checks (hard constraints): G1/G2/G3
- 8 scoring dimensions:
  - Important items (x2): S1 Mainline, S2 Logic, S3 Interactivity, S9 Dialogue Coherence
  - Regular items (x1): S4 Naturalness, S5 Informativeness, S6 Diversity&Breadth, S8 Question Quality

Total score: R = 2*(S1+S2+S3+S9) + (S4+S5+S6+S8)
Maximum score: R_max = 60
Normalization: R_norm = R / 60
"""

import json
import re
from typing import Dict, List, Tuple, Optional
from data_structures import ExplorationState
from data_loader import VideoEventGraph
from llm_interface import LLMInterface


class JudgeEvaluator:
    """
    Grouped Judge evaluator.
    
    Group 1: gate checks (G1/G2/G3) - rule-based
    Group 2: mainline scoring (S1) - LLM
    Group 3: logic and interactivity (S2/S3) - LLM  
    Group 4: dialogue quality (S4/S5/S6/S8) - LLM (S6 merges breadth + diversity)
    Group 5: dialogue coherence (S9) - LLM
    """
    
    def __init__(
        self,
        graph: VideoEventGraph,
        judge_llm: Optional[LLMInterface] = None,
        video_summary: str = "",
        scoring_scale: int = 5
    ):
        self.graph = graph
        self.judge_llm = judge_llm
        self.video_summary = video_summary
        self.scoring_scale = scoring_scale  # 5-point or 10-point scale
        
        # Maximum total score: 6-dimension version
        # - Important items (x2): S1 Mainline, S2 Coherence
        # - Regular items (x1): S3 Interactivity, S4 Substance, S5 Naturalness, S6 Information Gain
        # Total = 2x(S1 + S2) + (S3 + S4 + S5 + S6)
        # scoring_scale=5: max = 2*(5+5) + (5+5+5+5) = 40
        # scoring_scale=10: max = 2*(10+10) + (10+10+10+10) = 80
        num_important_items = 2  # S1, S2
        num_regular_items = 4  # S3, S4, S5, S6
        self.max_total_reward = 2 * (num_important_items * scoring_scale) + (num_regular_items * scoring_scale)
    
    def evaluate(
        self,
        state: ExplorationState,
        trajectory: List[Dict],
        is_from_root: bool
    ) -> Dict:
        """
        Full evaluation pipeline - 6 dimensions.
        
        6 dimensions:
        - S1: Mainline Value - weight x2
        - S2: Coherence (narrative coherence, logic of the question sequence) - weight x2
        - S3: Interactivity (dialogue interactivity, questions depending on answers) - weight x1
        - S4: Substance (content substance) - weight x1
        - S5: Naturalness - weight x1
        - S6: Information Gain - weight x1
        
        Returns:
            {
                'gates': {G1/G2/G3 results},
                'scores': {S1, S2, S3, S4, S5, S6},
                'final_reward': R,
                'reward_normalized': R_norm
            }
        """
        result = {
            'gates': {},
            'scores': {},
            'final_reward': 0,
            'reward_normalized': 0.0
        }
        
        # === Group 1: gate checks (fail fast) ===
        print("  [Judge] Checking gates...")
        gates = self.check_gates(state)
        result['gates'] = gates
        
        if not all(g['pass'] for g in gates.values()):
            failed_gates = [k for k, v in gates.items() if not v['pass']]
            result['reason'] = f"Gate failed: {failed_gates}"
            print(f"  [Judge] ✗ Gates failed: {failed_gates}")
            return result
        
        print("  [Judge] ✓ All gates passed")
        
        # === Scoring dimensions (6, scored independently) ===
        print("  [Judge] Scoring dimensions...")
        
        # S1: Mainline Value
        result['scores']['S1'] = self._score_S1_mainline_only(state)
        
        # S2: Coherence (narrative coherence - question sequence only)
        result['scores']['S2'] = self._score_S2_coherence_only(state, trajectory)
        
        # S3: Interactivity (questions depending on answers)
        result['scores']['S3'] = self._score_S3_interactivity_only(state)
        
        # S4: Substance (content substance)
        result['scores']['S4'] = self._score_S4_substance_only(state, trajectory)
        
        # S5: Naturalness
        result['scores']['S5'] = self._score_S5_naturalness_only(state)
        
        # S6: Information Gain
        result['scores']['S6'] = self._score_S6_information_gain_only(state)
        
        # Total score: S1 and S2 are important items (x2), S3/S4/S5/S6 are regular items (x1)
        s1 = result['scores']['S1']
        s2 = result['scores']['S2']
        s3 = result['scores']['S3']
        s4 = result['scores']['S4']
        s5 = result['scores']['S5']
        s6 = result['scores']['S6']
        
        # Total = 2x(S1 + S2) + (S3 + S4 + S5 + S6)
        R = 2 * (s1 + s2) + (s3 + s4 + s5 + s6)
        R_norm = R / float(self.max_total_reward)
        
        result['final_reward'] = R
        result['reward_normalized'] = R_norm
        
        # Print score details (with dimension descriptions)
        print(f"  [Judge] Scores:")
        print(f"    S1 (Mainline) = {s1}/{self.scoring_scale}")
        print(f"    S2 (Coherence) = {s2}/{self.scoring_scale}")
        print(f"    S3 (Interactivity) = {s3}/{self.scoring_scale}")
        print(f"    S4 (Substance) = {s4}/{self.scoring_scale}")
        print(f"    S5 (Naturalness) = {s5}/{self.scoring_scale}")
        print(f"    S6 (Information Gain) = {s6}/{self.scoring_scale}")
        print(f"  [Judge] Total: {R}/{self.max_total_reward} → {R_norm:.3f}")
        
        return result
    
    # ============ Group 1: gate checks (rule-based) ============
    
    def check_gates(self, state: ExplorationState) -> Dict:
        """
        Gate checks (all 3 together, rule-based).
        
        Returns:
            {
                'G1_streaming': {'pass': bool, 'reason': str},
                'G2_grounded': {'pass': bool, 'reason': str},
                'G3_structure': {'pass': bool, 'reason': str}
            }
        """
        gates = {}
        
        # G1: Streaming Compliance
        gates['G1_streaming'] = self._check_streaming(state)
        
        # G2: Video Grounding
        gates['G2_grounded'] = self._check_grounding(state)
        
        # G3: Structure Usability
        gates['G3_structure'] = self._check_structure(state)
        
        # G4: No Repetitive Questions (NEW)
        gates['G4_no_repetition'] = self._check_question_repetition(state)
        
        return gates
    
    def _check_streaming(self, state: ExplorationState) -> Dict:
        """Check the streaming constraint: the event of every fact used in a turn must end before the question time (end <= ask_time)."""
        for i, (ask_time, used_facts) in enumerate(zip(state.ask_times, state.used_facts)):
            for fact_id in used_facts:
                # Extract the fact's time (from event_id)
                if '@E' in fact_id:
                    event_id_str = fact_id.split('@E')[1].split('_')[0]
                    try:
                        event_id = int(event_id_str)
                        if event_id in self.graph.events:
                            event = self.graph.events[event_id]
                            if event.end > ask_time:  # Eq. (9): the event must be complete by the question time
                                return {
                                    'pass': False,
                                    'reason': f'Turn {i+1} uses future fact from Event{event_id} (ends at {event.end}s > ask_time {ask_time}s)'
                                }
                    except (ValueError, IndexError):
                        pass
        
        return {'pass': True, 'reason': 'All answers respect time constraints'}
    
    def _check_grounding(self, state: ExplorationState) -> Dict:
        """Check video grounding: QA should be based on event descriptions, not common knowledge."""
        # G2: decide whether the generated QA is grounded in event descriptions
        # Basic check: answers must have substantive content (not too short or too vague)
        
        for i, (q, a) in enumerate(state.dialogue):
            # Check answer length (very short answers are likely generic common-knowledge answers)
            if not a or len(a.strip()) < 15:
                return {
                    'pass': False,
                    'reason': f'Turn {i+1} has very brief answer (likely generic/common knowledge, not event-based)'
                }
            
            # Answers must not be purely generic (common generic answer patterns)
            generic_patterns = [
                'yes', 'no', 'maybe', 'i don\'t know', 'not sure',
                # Chinese equivalents of the generic answers above (yes, no, maybe, don't know, not sure)
                '\u662f\u7684', '\u4e0d\u662f', '\u53ef\u80fd', '\u4e0d\u77e5\u9053', '\u4e0d\u786e\u5b9a'
            ]
            answer_lower = a.lower().strip()
            if answer_lower in generic_patterns:
                return {
                    'pass': False,
                    'reason': f'Turn {i+1} has generic answer not grounded in specific event content'
                }
        
        # If used_facts is provided, it serves as extra confidence evidence (not required)
        if hasattr(state, 'used_facts') and state.used_facts:
            # If used_facts exists, check that most answers cite facts
            turns_with_facts = sum(1 for facts in state.used_facts if facts and len(facts) > 0)
            fact_ratio = turns_with_facts / len(state.dialogue) if state.dialogue else 0
            
            # If fewer than 30% of answers cite facts, something may be wrong
            if fact_ratio < 0.3:
                return {
                    'pass': False,
                    'reason': f'Only {turns_with_facts}/{len(state.dialogue)} turns reference specific video content (less than 30%)'
                }
        
        return {'pass': True, 'reason': 'Answers appear to be grounded in event descriptions'}
    
    def _check_structure(self, state: ExplorationState) -> Dict:
        """Check dialogue structure: at least 3 valid dialogue turns."""
        if len(state.dialogue) < 3:
            return {
                'pass': False,
                'reason': f'Only {len(state.dialogue)} turns (minimum 3 required)'
            }
        
        # Check for empty answers
        empty_count = sum(1 for q, a in state.dialogue if not a or len(a.strip()) < 10)
        if empty_count > len(state.dialogue) // 2:
            return {
                'pass': False,
                'reason': f'{empty_count}/{len(state.dialogue)} turns have empty/trivial answers'
            }
        
        return {'pass': True, 'reason': 'Dialogue structure is usable'}
    
    def _check_question_repetition(self, state: ExplorationState) -> Dict:
        """Check question repetition: consecutive questions must not be semantically similar."""
        if len(state.dialogue) < 2:
            return {'pass': True, 'reason': 'Not enough turns to check repetition'}
        
        def get_question_keywords(question: str) -> set:
            """Extract question keywords (simple bag-of-words)."""
            # Remove common question words and stop words
            stopwords = {'what', 'how', 'why', 'when', 'where', 'who', 'did', 'was', 'were', 
                        'is', 'are', 'the', 'a', 'an', 'to', 'of', 'in', 'on', 'at', 'for',
                        'this', 'that', 'these', 'those', 'from', 'by', 'with'}
            words = question.lower().split()
            return {w for w in words if w not in stopwords and len(w) > 3}
        
        questions = [q for q, a in state.dialogue]
        
        # Check for highly similar questions within 3 consecutive turns
        for i in range(len(questions)):
            current_keywords = get_question_keywords(questions[i])
            if not current_keywords:
                continue
            
            # Check the previous 2 turns (if present)
            for j in range(max(0, i-2), i):
                prev_keywords = get_question_keywords(questions[j])
                if not prev_keywords:
                    continue
                
                # Compute Jaccard similarity
                intersection = current_keywords & prev_keywords
                union = current_keywords | prev_keywords
                similarity = len(intersection) / len(union) if union else 0
                
                # Similarity above 70% counts as repetition
                if similarity > 0.7:
                    return {
                        'pass': False,
                        'reason': f'Turn {i+1} question too similar to Turn {j+1} (similarity={similarity:.2f}): "{questions[i][:60]}..." vs "{questions[j][:60]}..."'
                    }
        
        return {'pass': True, 'reason': 'No repetitive questions detected'}
    
    # ============ Group 2: mainline scoring (LLM) ============
    
    def score_mainline(self, state: ExplorationState) -> int:
        """
        S1: Mainline Value (0-5)
        
        Requires the LLM to assess how related the dialogue is to the video mainline.
        Input: state.dialogue + video_summary
        """
        if not self.judge_llm or not self.video_summary:
            # Fall back to heuristics - DISABLED for production
            # return self._heuristic_mainline(state)
            # Default score when LLM unavailable (60% of max)
            return int(self.scoring_scale * 0.6)
        
        prompt = self._build_mainline_prompt(state)
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are a dialogue quality evaluator."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                enable_thinking=False,
                max_new_tokens=8192
            )
            
            # Parse the score
            # Default score is 60% of the maximum (5-point scale = 3, 10-point scale = 6)
            default_score = int(self.scoring_scale * 0.6)
            score = self._parse_score(response, default=default_score)
            return min(self.scoring_scale, max(0, score))
        
        except Exception as e:
            print(f"  [Judge] S1 LLM failed: {e}, using default score")
            # return self._heuristic_mainline(state)  # Heuristic disabled
            # Default score (60% of max)
            return int(self.scoring_scale * 0.6)
    
    def _build_mainline_prompt(self, state: ExplorationState) -> str:
        """Build the S1 mainline scoring prompt."""
        dialogue_text = "\n".join([
            f"Turn {i+1}:\nQ: {q}\nA: {a}"
            for i, (q, a) in enumerate(state.dialogue)
        ])
        
        # Generate the scoring rubric according to scoring_scale
        criteria = self._get_criteria_text(self.scoring_scale)
        
        # Adjust the rubric description according to scoring_scale
        if self.scoring_scale == 10:
            detailed_criteria = """
**Detailed Criteria (0-10 scale):**
9-10: Exceptionally covers ALL key storyline points with deep, insightful explanations
7-8: Covers most key points with good depth
5-6: Covers some important aspects but lacks depth or completeness
3-4: Mentions main story but very shallow/fragmented
1-2: Mostly tangential, generic, or off-topic
0: Completely irrelevant or no content
"""
        else:  # 5-point scale
            detailed_criteria = """
**Detailed Criteria (0-5 scale):**
5: Exceptionally covers ALL key storyline points with deep, insightful explanations
4: Covers most key points with good depth
3: Covers some important aspects but lacks depth or completeness
2: Mentions main story but very shallow/fragmented
1: Mostly tangential, generic, or off-topic
0: Completely irrelevant or no content
"""
        
        return f"""Video Summary:
{self.video_summary[:1000]}

Dialogue:
{dialogue_text}

**Task**: Rate how well this dialogue helps understand the video's main storyline, key conflicts, and important developments (0-{self.scoring_scale}).

{detailed_criteria}

Be critical. Reserve top scores only for truly exceptional coverage.
Return only a number 0-{self.scoring_scale}.
"""
    
    def _heuristic_mainline(self, state: ExplorationState) -> int:
        """Heuristic S1 score."""
        # Based on the number of dialogue turns and facts
        num_turns = len(state.dialogue)
        num_facts = len(state.facts_exposed)
        
        score = min(self.scoring_scale, num_turns // 2 + num_facts // 5)
        return score
    
    # ============ Merged scoring methods (simplified to 4 dimensions) ============
    
    def score_coherence_combined(
        self,
        state: ExplorationState,
        trajectory: List[Dict],
        is_from_root: bool
    ) -> int:
        """
        S_coherence: merges S2 (logical coherence) + S3 (interactivity) + S9 (dialogue integrity)
        
        Jointly evaluates the logical coherence, interactivity, and integrity of the dialogue.
        """
        if not self.judge_llm:
            # Fall back to heuristics
            return self._heuristic_coherence_combined(state, is_from_root)
        
        prompt = self._build_coherence_combined_prompt(state, trajectory, is_from_root)
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are a dialogue quality evaluator."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                enable_thinking=False,
                max_new_tokens=8192
            )
            
            # Default score is 60% of the maximum (5-point scale = 3, 10-point scale = 6)
            default_score = int(self.scoring_scale * 0.6)
            score = self._parse_score(response, default=default_score)
            return min(self.scoring_scale, max(0, score))
        
        except Exception as e:
            print(f"  [Judge] S_coherence LLM failed: {e}, using heuristic")
            return self._heuristic_coherence_combined(state, is_from_root)
    
    def score_naturalness(self, state: ExplorationState) -> int:
        """
        S4: Naturalness - naturalness of the dialogue
        """
        if not self.judge_llm:
            return self._heuristic_naturalness(state)
        
        prompt = self._build_naturalness_prompt(state)
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are a dialogue quality evaluator."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                enable_thinking=False,
                max_new_tokens=8192
            )
            
            # Default score is 60% of the maximum (5-point scale = 3, 10-point scale = 6)
            default_score = int(self.scoring_scale * 0.6)
            score = self._parse_score(response, default=default_score)
            return min(self.scoring_scale, max(0, score))
        
        except Exception as e:
            print(f"  [Judge] S4_naturalness LLM failed: {e}, using heuristic")
            return self._heuristic_naturalness(state)
    
    def score_informativeness_combined(
        self,
        state: ExplorationState,
        trajectory: List[Dict]
    ) -> int:
        """
        S_informativeness: merges S5 (information depth) + S6 (diversity)
        
        Jointly evaluates the informativeness and diversity of the dialogue.
        """
        if not self.judge_llm:
            return self._heuristic_informativeness_combined(state, trajectory)
        
        prompt = self._build_informativeness_combined_prompt(state, trajectory)
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are a dialogue quality evaluator."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                enable_thinking=False,
                max_new_tokens=8192
            )
            
            print(f"  [Judge DEBUG S3] Response: {response}")

            # Try to parse JSON
            default_score = int(self.scoring_scale * 0.6)
            try:
                json_result = self._parse_json_scores(response, keys=["score"])
                score = json_result.get("score", 0)
                # Parse JSON success but score might be 0? 
                # If parse_json failed it usually returns 0 for that key.
                # So we might want to verify if 0 is a genuine score or failure.
                # For simplicity, if json returns non-zero, use it. If 0, try fallback or accept it.
                if score == 0 and "score" not in response.lower():
                     # Fallback to regex if likely failed
                     score = self._parse_score(response, default=default_score)
            except:
                score = self._parse_score(response, default=default_score)
                
            return min(self.scoring_scale, max(0, score))
        
        except Exception as e:
            print(f"  [Judge] S_informativeness LLM failed: {e}, using heuristic")
            return self._heuristic_informativeness_combined(state, trajectory)
    
    # ============ Group 3: logic and interactivity (LLM) - deprecated, kept for compatibility ============
    
    def score_logic_and_interaction(
        self,
        state: ExplorationState,
        trajectory: List[Dict],
        is_from_root: bool
    ) -> Dict[str, int]:
        """
        S2: Coherence & Logic (0-5)
        S3: Interactivity (0-5)
        
        Requires the LLM to assess logical coherence and interactivity.
        Input: state.dialogue + trajectory (jump information) + is_from_root
        """
        if not self.judge_llm:
            # Fall back to heuristics - DISABLED for production
            # return self._heuristic_logic_interaction(state, is_from_root)
            # Default scores (60% of max)
            default_score = int(self.scoring_scale * 0.6)
            return {'S2_coherence': default_score, 'S3_interactivity': default_score}
        
        prompt = self._build_logic_interaction_prompt(state, trajectory, is_from_root)
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are a dialogue quality evaluator."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                enable_thinking=False,
                max_new_tokens=8192
            )
            
            # Parse JSON
            scores = self._parse_json_scores(response, ['S2_coherence', 'S3_interactivity'])
            return {
                'S2_coherence': min(self.scoring_scale, max(0, scores.get('S2_coherence', 3))),
                'S3_interactivity': min(self.scoring_scale, max(0, scores.get('S3_interactivity', 3)))
            }
        
        except Exception as e:
            print(f"  [Judge] S2/S3 LLM failed: {e}, using default scores")
            # return self._heuristic_logic_interaction(state, is_from_root)  # Heuristic disabled
            # Default scores (60% of max)
            default_score = int(self.scoring_scale * 0.6)
            return {'S2_coherence': default_score, 'S3_interactivity': default_score}
    
    def _build_logic_interaction_prompt(
        self,
        state: ExplorationState,
        trajectory: List[Dict],
        is_from_root: bool
    ) -> str:
        """Build the S2/S3 scoring prompt (enhanced version)."""
        dialogue_text = "\n".join([
            f"Turn {i+1} (at {t:.1f}s):\nQ: {q}\nA: {a}"
            for i, ((q, a), t) in enumerate(zip(state.dialogue, state.ask_times))
        ])
        
        # **Improvement: detailed trajectory information**
        jumps = []
        for step in trajectory[:15]:  # Show more steps
            exp_action = step.get('exploration_action', 'UNKNOWN')
            target = step.get('target', '?')
            state_after = step.get('state_after', '?')
            jumps.append(f"Step {step['step']}: {exp_action}→{target} (now at {state_after})")
        jump_text = "\n".join(jumps) if jumps else "No trajectory data"
        
        # Generate different rubrics according to scoring_scale
        if self.scoring_scale == 10:
            criteria = """
1. **S2_coherence** (0-10): Logic coherence and smooth transitions
   - Are event jumps well-bridged with explanations?
   - Does reasoning flow naturally across turns?
   - 9-10: Perfect logical flow, sophisticated transitions
   - 7-8: Good flow with mostly smooth connections
   - 5-6: Acceptable but noticeable gaps or awkward jumps
   - 3-4: Choppy flow with frequent logical breaks
   - 1-2: Incoherent or contradictory
   - 0: Completely incoherent

2. **S3_interactivity** (0-10): Interactive dialogue flow
   - Do questions genuinely build on prior answers?
   - Are there meaningful follow-ups or clarifications?
   - 9-10: Exceptional depth - questions reveal new insights based on prior turns
   - 7-8: Strong interaction with clear follow-up chains
   - 5-6: Limited interaction - some references to earlier content
   - 3-4: Minimal interaction - mostly independent Q&A pairs
   - 1-2: Pure monologue, no connection between turns
   - 0: No interaction whatsoever
"""
        else:  # 5-point scale
            criteria = """
1. **S2_coherence** (0-5): Logic coherence and smooth transitions
   - Are event jumps well-bridged with explanations?
   - Does reasoning flow naturally across turns?
   - 5: Perfect logical flow, sophisticated transitions
   - 4: Good flow with mostly smooth connections
   - 3: Acceptable but noticeable gaps or awkward jumps
   - 2: Choppy flow with frequent logical breaks
   - 1: Incoherent or contradictory
   - 0: Completely incoherent

2. **S3_interactivity** (0-5): Interactive dialogue flow
   - Do questions genuinely build on prior answers?
   - Are there meaningful follow-ups or clarifications?
   - 5: Exceptional depth - questions reveal new insights based on prior turns
   - 4: Strong interaction with clear follow-up chains
   - 3: Limited interaction - some references to earlier content
   - 2: Minimal interaction - mostly independent Q&A pairs
   - 1: Pure monologue, no connection between turns
   - 0: No interaction whatsoever
"""
        
        return f"""Dialogue:
{dialogue_text}

Trajectory (detailed exploration path):
{jump_text}

Is complete path from root: {is_from_root}

**Task**: Evaluate two aspects with critical standards:

**Criteria (be demanding):**

{criteria}

Be critical. Reserve top scores for strong coherence/interaction.
Return JSON: {{"S2_coherence": X, "S3_interactivity": Y}}
"""
    
    def _heuristic_logic_interaction(
        self,
        state: ExplorationState,
        is_from_root: bool
    ) -> Dict[str, int]:
        """Heuristic S2/S3 scores."""
        num_turns = len(state.dialogue)
        
        # S2: a complete path is more logically coherent
        s2 = 4 if is_from_root else 3
        s2 = min(5, s2 + num_turns // 5)
        
        # S3: more dialogue turns mean better interactivity
        s3 = min(5, 2 + num_turns // 2)
        
        return {'S2_coherence': s2, 'S3_interactivity': s3}
    
    # ============ Group 4: dialogue quality (LLM) ============
    
    def score_dialogue_quality(
        self,
        state: ExplorationState,
        trajectory: List[Dict]
    ) -> Dict[str, int]:
        """
        S4-S9: 6 dimensions of dialogue quality (evaluated jointly)
        
        S4: Naturalness (0-5)
        S5: Informativeness & Depth (0-5)
        S6: Breadth (0-5)
        S7: Diversity (0-5)
        S8: Question Quality (0-5)
        S9: Dialogue Coherence (0-5) **new**
        
        S9 is merged into a single LLM call.
        """
        if not self.judge_llm:
            # Fall back to heuristics - DISABLED for production
            # return self._heuristic_dialogue_quality(state, trajectory)
            default_score = int(self.scoring_scale * 0.6)
            return {
                'S4_naturalness': default_score,
                'S5_informativeness': default_score,
                'S6_diversity': default_score,
                'S8_question_quality': default_score,
                'S9_dialogue_coherence': default_score
            }
        
        prompt = self._build_dialogue_quality_prompt(state, trajectory)
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are a dialogue quality evaluator."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                enable_thinking=False,
                max_new_tokens=8192  # Larger token limit
            )
            
            # Parse the 5 scores
            scores = self._parse_json_scores(
                response,
                ['S4_naturalness', 'S5_informativeness', 'S6_diversity', 'S8_question_quality', 'S9_dialogue_coherence']
            )
            
            return {
                'S4_naturalness': min(self.scoring_scale, max(0, scores.get('S4_naturalness', 3))),
                'S5_informativeness': min(self.scoring_scale, max(0, scores.get('S5_informativeness', 3))),
                'S6_diversity': min(self.scoring_scale, max(0, scores.get('S6_diversity', 3))),
                'S8_question_quality': min(self.scoring_scale, max(0, scores.get('S8_question_quality', 3))),
                'S9_dialogue_coherence': min(self.scoring_scale, max(0, scores.get('S9_dialogue_coherence', 3)))
            }
        
        except Exception as e:
            print(f"  [Judge] S4-S9 LLM failed: {e}, using default scores")
            # return self._heuristic_dialogue_quality(state, trajectory)  # Heuristic disabled
            default_score = int(self.scoring_scale * 0.6)
            return {
                'S4_naturalness': default_score,
                'S5_informativeness': default_score,
                'S6_diversity': default_score,
                'S8_question_quality': default_score,
                'S9_dialogue_coherence': default_score
            }
    
    def _build_dialogue_quality_prompt(self, state: ExplorationState, trajectory: List[Dict]) -> str:
        """Build the S4-S9 scoring prompt (enhanced version)."""
        
        # **Enhancement 1: detailed dialogue + fact content**
        dialogue_with_facts = []
        all_facts_used = set()
        for i, ((q, a), facts) in enumerate(zip(state.dialogue, state.used_facts)):
            dialogue_with_facts.append(f"Turn {i+1}:")
            dialogue_with_facts.append(f"Q: {q}")
            # Show the full answer (no length limit)
            dialogue_with_facts.append(f"A: {a}")
            # Show the facts actually used (first 3)
            if facts:
                fact_preview = ", ".join(list(facts)[:3])
                if len(facts) > 3:
                    fact_preview += f" (+{len(facts)-3} more)"
                dialogue_with_facts.append(f"Facts used: {fact_preview}")
                all_facts_used.update(facts)
            dialogue_with_facts.append("")
        
        dialogue_text = "\n".join(dialogue_with_facts)
        
        # **Enhancement 2: statistics**
        # Extract the events involved
        events_visited = set()
        entities_visited = set()
        for item in trajectory:
            state_after = item.get('state_after', '')
            if '@E' in str(state_after):
                parts = str(state_after).split('@E')
                if len(parts) == 2:
                    entity = parts[0]
                    event_id = parts[1]
                    entities_visited.add(entity)
                    events_visited.add(event_id)
        
        # Time span
        time_span = 0
        if state.ask_times:
            time_span = max(state.ask_times) - min(state.ask_times) if len(state.ask_times) > 1 else 0
        
        stats_text = f"""
**Dialogue Coverage Statistics**:
- Total turns: {len(state.dialogue)}
- Total facts used: {len(all_facts_used)}
- Events covered: {len(events_visited)} events
- Entities mentioned: {len(entities_visited)} different entities
- Time span: {time_span:.1f} seconds
"""
        
        # Generate different rubrics according to scoring_scale
        if self.scoring_scale == 10:
            criteria = """
1. **S4_naturalness** (0-10): Natural language flow
   - 9-10: Exceptionally natural, human-like conversation
   - 7-8: Natural with minor template patterns
   - 5-6: Functional but noticeably formulaic
   - 3-4: Stiff, template-driven
   - 1-2: Mechanical, artificial
   - 0: Completely unnatural or incoherent

2. **S5_informativeness** (0-10): Information depth and novelty
   - 9-10: Rich, novel insights with substantial depth
   - 7-8: Good new information with decent depth
   - 5-6: Basic new info, limited depth
   - 3-4: Shallow or minor new content
   - 1-2: Repetitive, obvious, no depth
   - 0: No informative content

3. **S6_diversity** (0-10): Question variety + topic breadth + entity coverage
   - **CRITICAL: Heavily penalize repetitive questions**
   - 9-10: Excellent - diverse question types, multiple topics/entities, wide temporal coverage, zero repetition
   - 7-8: Good - varied questions, covers 3+ entities/aspects, minimal overlap
   - 5-6: Moderate - some variety, 2-3 entities/topics, no obvious repetition
   - 3-4: Limited - narrow focus, noticeable repetitive patterns or semantically similar questions
   - 1-2: Poor - monotonous questions, single narrow point, or contains repetitive questions
   - 0: No diversity, all questions identical

4. **S8_question_quality** (0-10): How well questions drive understanding
   - 9-10: Questions reveal deep insights, drive narrative
   - 7-8: Questions are insightful and effective
   - 5-6: Questions functional but not insightful
   - 3-4: Questions basic or partially redundant
   - 1-2: Vague, meaningless, or highly repetitive
   - 0: No valid questions

5. **S9_dialogue_coherence** (0-10): Overall narrative coherence with cross-turn buildup
   - 9-10: Exceptional - later turns build on earlier facts, interconnected story
   - 7-8: Strong coherence with clear dependencies and references to previous turns
   - 5-6: Moderate - some references to earlier content
   - 3-4: Weak - mostly independent Q&A pairs
   - 1-2: No coherence - pure collection of unrelated Q&A
   - 0: Completely disconnected or nonsensical
"""
        else:  # 5-point scale
            criteria = """
1. **S4_naturalness** (0-5): Natural language flow
   - 5: Exceptionally natural, human-like conversation
   - 4: Natural with minor template patterns
   - 3: Functional but noticeably formulaic
   - 2: Stiff, template-driven
   - 1: Mechanical, artificial
   - 0: Completely unnatural or incoherent

2. **S5_informativeness** (0-5): Information depth and novelty
   - 5: Rich, novel insights with substantial depth
   - 4: Good new information with decent depth
   - 3: Basic new info, limited depth
   - 2: Shallow or minor new content
   - 1: Repetitive, obvious, no depth
   - 0: No informative content

3. **S6_diversity** (0-5): Question variety + topic breadth + entity coverage
   - **CRITICAL: Heavily penalize repetitive questions**
   - 5: Excellent - diverse question types, multiple topics/entities, wide temporal coverage, zero repetition
   - 4: Good - varied questions, covers 3+ entities/aspects, minimal overlap
   - 3: Moderate - some variety, 2-3 entities/topics, no obvious repetition
   - 2: Limited - narrow focus, noticeable repetitive patterns or semantically similar questions
   - 1: Poor - monotonous questions, single narrow point, or contains repetitive questions
   - 0: No diversity, all questions identical

4. **S8_question_quality** (0-5): How well questions drive understanding
   - 5: Questions reveal deep insights, drive narrative
   - 4: Questions are insightful and effective
   - 3: Questions functional but not insightful
   - 2: Questions basic or partially redundant
   - 1: Vague, meaningless, or highly repetitive
   - 0: No valid questions

5. **S9_dialogue_coherence** (0-5): Overall narrative coherence with cross-turn buildup
   - 5: Exceptional - later turns build on earlier facts, interconnected story
   - 4: Strong coherence with clear dependencies and references to previous turns
   - 3: Moderate - some references to earlier content
   - 2: Weak - mostly independent Q&A pairs
   - 1: No coherence - pure collection of unrelated Q&A
   - 0: Completely disconnected or nonsensical
"""
        
        return f"""Dialogue:
{dialogue_text}

{stats_text}


**Task**: Critically evaluate 5 aspects of dialogue quality (each 0-{self.scoring_scale}):

**Criteria:**

{criteria}

Be critical. Reserve top scores for genuinely high quality.

Return JSON: {{
    "S4_naturalness": X,
    "S5_informativeness": Y,
    "S6_diversity": Z,
    "S8_question_quality": W,
    "S9_dialogue_coherence": U
}}
"""
    
    def _heuristic_dialogue_quality(self, state: ExplorationState, trajectory: List[Dict]) -> Dict[str, int]:
        """Heuristic S4-S8 scores."""
        num_turns = len(state.dialogue)
        num_facts = len(state.facts_exposed)
        
        # Compute the number of visited events and entity diversity from the trajectory
        visited_events = set()
        for step in trajectory:
            if 'state_after' in step:
                visited_events.add(step['state_after'].current_event)
        
        # Heuristic score merging breadth and diversity
        # diversity = min(event coverage, dialogue-turn diversity)
        event_diversity = min(5, len(visited_events))
        turn_diversity = min(5, 2 + num_turns // 2)
        combined_diversity = min(5, (event_diversity + turn_diversity) // 2)
        
        return {
            'S4_naturalness': min(5, 2 + num_turns // 3),
            'S5_informativeness': min(5, num_facts // 3),
            'S6_diversity': combined_diversity,  # Merges breadth and diversity
            'S8_question_quality': min(5, 2 + num_turns // 2)
        }
    
    # ============ Group 5: S9 dialogue integrity/coherence (LLM or heuristic) ============
    
    def score_dialogue_coherence(self, state: ExplorationState) -> int:
        """
        S9: Dialogue Dependency/Coherence (0-5)
        Evaluate dialogue integrity: how later turns depend on and refer to earlier turns.
        
        Rubric:
        - 5: the dialogue forms a complete story; later QA clearly depends on/extends earlier content
        - 3: some coherence; some turns are related
        - 1: turns are relatively independent; no overall narrative
        
        Prefers LLM evaluation; falls back to heuristics.
        """
        if not self.judge_llm:
            return self._heuristic_dialogue_coherence(state)
        
        prompt = self._build_dialogue_coherence_prompt(state)
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are a dialogue coherence evaluator."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                enable_thinking=False,
                max_new_tokens=8192
            )
            
            # Parse the score
            score_dict = self._parse_json_scores(response, ['S9_dialogue_coherence'])
            score = score_dict.get('S9_dialogue_coherence', 3)
            return min(self.scoring_scale, max(0, score))
        
        except Exception as e:
            print(f"  [Judge] S9 LLM failed: {e}, using heuristic")
            return self._heuristic_dialogue_coherence(state)
    
    def _build_dialogue_coherence_prompt(self, state: ExplorationState) -> str:
        """Build the S9 scoring prompt."""
        dialogue_text = []
        for i, (q, a) in enumerate(state.dialogue, 1):
            dialogue_text.append(f"Turn {i}:")
            dialogue_text.append(f"Q: {q}")
            dialogue_text.append(f"A: {a[:150]}..." if len(a) > 150 else f"A: {a}")
            dialogue_text.append("")
        
        # Generate different rubrics according to scoring_scale
        if self.scoring_scale == 10:
            criteria = """
- **9-10**: Exceptional - Dialogue forms a complete, interconnected story
  - Later questions directly reference specific earlier answers
  - Clear progression and deepening of understanding
  - Feels like a natural conversation, not isolated Q&A

- **7-8**: Strong coherence with clear dependencies
  - Multiple turns build on prior content
  - Good narrative thread throughout

- **5-6**: Moderate coherence
  - Some turns reference earlier content
  - Partial narrative connection
  - Mix of dependent and independent turns

- **3-4**: Weak coherence
  - Few connections between turns
  - Mostly independent Q&A pairs
  - Minimal narrative flow

- **1-2**: No coherence
  - All turns are completely independent
  - No references to prior content
  - Pure collection of unrelated Q&A

- **0**: Completely disconnected or nonsensical
"""
        else:  # 5-point scale
            criteria = """
- **5**: Exceptional - Dialogue forms a complete, interconnected story
  - Later questions directly reference specific earlier answers
  - Clear progression and deepening of understanding
  - Feels like a natural conversation, not isolated Q&A

- **4**: Strong coherence with clear dependencies
  - Multiple turns build on prior content
  - Good narrative thread throughout

- **3**: Moderate coherence
  - Some turns reference earlier content
  - Partial narrative connection
  - Mix of dependent and independent turns

- **2**: Weak coherence
  - Few connections between turns
  - Mostly independent Q&A pairs
  - Minimal narrative flow

- **1**: No coherence
  - All turns are completely independent
  - No references to prior content
  - Pure collection of unrelated Q&A

- **0**: Completely disconnected or nonsensical
"""
        
        return f"""Dialogue:
{chr(10).join(dialogue_text)}


**Task**: Critically evaluate S9_dialogue_coherence (0-{self.scoring_scale})

**Criteria:**

Does the dialogue form a coherent narrative where later turns genuinely build upon earlier ones?

{criteria}

Be critical. Reserve top scores for truly coherent narratives.

Return JSON: {{
    "S9_dialogue_coherence": X
}}
"""
    
    def _heuristic_dialogue_coherence(self, state: ExplorationState) -> int:
        """Heuristic S9 score: based on the number of turns and structure."""
        num_turns = len(state.dialogue)
        
        if num_turns <= 2:
            return min(self.scoring_scale // 2, 2)  # Too short for deep coherence
        elif num_turns <= 4:
            return min(self.scoring_scale // 2 + 1, 3)  # Medium length; assume some coherence
        else:
            return min(self.scoring_scale - 1, 4)  # Longer dialogues usually have better integrity
    
    # ============ Helper methods for the new merged dimensions ============
    
    def _build_coherence_combined_prompt(
        self,
        state: ExplorationState,
        trajectory: List[Dict],
        is_from_root: bool
    ) -> str:
        """Build the S2 overall coherence scoring prompt (merges S2+S3+S9)."""
        dialogue_text = "\n".join([
            f"Turn {i+1} (at {t:.1f}s):\nQ: {q}\nA: {a}"
            for i, ((q, a), t) in enumerate(zip(state.dialogue, state.ask_times))
        ])
        
        # Generate the scoring rubric according to scoring_scale
        if self.scoring_scale == 10:
            criteria = """
**Criteria (0-10 scale):**
9-10: Exceptional - Perfect logical flow, strong interactivity, forms complete interconnected story
7-8: Good - Smooth transitions, clear follow-ups, good narrative coherence
5-6: Acceptable - Some logical flow and references to earlier content
3-4: Below Average - Choppy flow, minimal interaction, mostly independent Q&A
1-2: Poor - Incoherent, no connection between turns
0: Completely incoherent or nonsensical
"""
        else:
            criteria = """
**Criteria (0-5 scale):**
5: Exceptional - Perfect logical flow, strong interactivity, forms complete interconnected story
4: Good - Smooth transitions, clear follow-ups, good narrative coherence  
3: Acceptable - Some logical flow and references to earlier content
2: Below Average - Choppy flow, minimal interaction, mostly independent Q&A
1: Poor - Incoherent, no connection between turns
0: Completely incoherent or nonsensical
"""
        
        return f"""Dialogue:
{dialogue_text}

Is complete path from root: {is_from_root}

**Task**: Evaluate S2 (Coherence) - the overall logical coherence, interactivity, and narrative flow (0-{self.scoring_scale})

This combines three aspects:
- Logical coherence and smooth transitions between turns
- Interactive dialogue flow (questions building on prior answers)
- Overall narrative coherence (later turns referencing earlier content)

{criteria}

Return only a number 0-{self.scoring_scale}.
"""
    
    def _build_naturalness_prompt(self, state: ExplorationState) -> str:
        """Build the S4 naturalness scoring prompt."""
        dialogue_text = "\n".join([
            f"Turn {i+1}:\nQ: {q}\nA: {a}"
            for i, (q, a) in enumerate(state.dialogue)
        ])
        
        # Generate the scoring rubric according to scoring_scale
        if self.scoring_scale == 10:
            criteria = """
**Criteria (0-10 scale):**
9-10: Exceptionally natural, human-like conversation
7-8: Natural with minor template patterns
5-6: Functional but noticeably formulaic
3-4: Stiff, template-driven
1-2: Mechanical, artificial
0: Completely unnatural or incoherent
"""
        else:
            criteria = """
**Criteria (0-5 scale):**
5: Exceptionally natural, human-like conversation
4: Natural with minor template patterns
3: Functional but noticeably formulaic
2: Stiff, template-driven
1: Mechanical, artificial
0: Completely unnatural or incoherent
"""
        
        return f"""Dialogue:
{dialogue_text}

**Task**: Evaluate S4 (Naturalness) - how natural and human-like the dialogue flows (0-{self.scoring_scale})

{criteria}

Return only a number 0-{self.scoring_scale}.
"""
    
    def _build_informativeness_combined_prompt(
        self,
        state: ExplorationState,
        trajectory: List[Dict]
    ) -> str:
        """Build the S3 informativeness scoring prompt (merges S5+S6)."""
        dialogue_with_facts = []
        all_facts_used = set()
        for i, ((q, a), facts) in enumerate(zip(state.dialogue, state.used_facts)):
            dialogue_with_facts.append(f"Turn {i+1}:")
            dialogue_with_facts.append(f"Q: {q}")
            dialogue_with_facts.append(f"A: {a}")
            if facts:
                fact_preview = ", ".join(list(facts)[:3])
                if len(facts) > 3:
                    fact_preview += f" (+{len(facts)-3} more)"
                dialogue_with_facts.append(f"Facts used: {fact_preview}")
                all_facts_used.update(facts)
            dialogue_with_facts.append("")
        
        dialogue_text = "\n".join(dialogue_with_facts)
        
        # Extract statistics
        events_visited = set()
        entities_visited = set()
        for item in trajectory:
            state_after = item.get('state_after', '')
            if '@E' in str(state_after):
                parts = str(state_after).split('@E')
                if len(parts) == 2:
                    entities_visited.add(parts[0])
                    events_visited.add(parts[1])
        
        stats = f"""
**Coverage Statistics**:
- Total turns: {len(state.dialogue)}
- Facts used: {len(all_facts_used)}
- Events covered: {len(events_visited)}
- Entities mentioned: {len(entities_visited)}
"""
        
        # Generate the scoring rubric according to scoring_scale
        # Generate the scoring rubric according to scoring_scale
        if self.scoring_scale == 10:
            criteria = """
**Criteria (0-10 scale):**
9-10: Excellent Substance - Provides rich, concrete details and specific facts. Answers are dense with useful information and fully address the questions with depth.
7-8: Good Substance - Provides clear information and some specific details. Answers are informative but could be more detailed.
5-6: Moderate - Basic information provided, but answers are somewhat generic or lack specific details.
3-4: Low Substance - Vague or surface-level responses. Little actual information conveyed.
1-2: Empty/Repetitive - responses are mostly fluff, repetition, or restating the question without new info.
0: No informative content.
"""
        else:
            criteria = """
**Criteria (0-5 scale):**
5: Excellent Substance - Rich, concrete details and specific facts. Dense with useful information.
4: Good Substance - Clear information with some specific details.
3: Moderate - Basic information, somewhat generic.
2: Low Substance - Vague or surface-level responses.
1: Empty/Repetitive - Mostly fluff or repetition.
0: No informative content.
"""
        
        return f"""Dialogue:
{dialogue_text}

{stats}

**Task**: Evaluate S3 (Informativeness) - Content Substance & Detail (0-{self.scoring_scale})

This combines:
- Information density (how much concrete info per turn)
- Specificity (use of specific facts, names, actions vs generic statements)
- Avoidance of fluff/empty phrases

{criteria}

Be critical. **Heavily penalize repetitive questions.**

Respond in JSON format:
{
  "score": <number 0-10>
}
"""
    
    # ============ Independent Scoring (For Maximum Differentiation) ============
    
    def _score_S1_mainline_only(self, state: ExplorationState) -> int:
        """S1: Mainline Relevance - Strict independent evaluation"""
        if not self.judge_llm or not self.video_summary:
            return self._heuristic_mainline(state)
        
        dialogue_text = "\n".join([f"Q: {q}\nA: {a}" for q, a in state.dialogue])
        
        rubric = """9-10: Covers ALL critical turning points, perfect alignment with summary
7-8: Covers most key events, minor gaps in storyline
5-6: Covers some events but misses important plot points
3-4: Mostly side events/background, weak mainline connection
1-2: No meaningful mainline coverage
0: Off-topic""" if self.scoring_scale == 10 else """5: Covers ALL critical turning points, perfect alignment
4: Covers most key events, minor gaps
3: Covers some events but misses important points
2: Mostly side events, weak connection
1: No meaningful mainline coverage
0: Off-topic"""
        
        prompt = f"""Video Summary (Ground Truth):
{self.video_summary}

Dialogue:
{dialogue_text}

**Task**: Evaluate S1 (Mainline Relevance) on a 0-{self.scoring_scale} scale.

**You are an EXTREMELY STRICT judge.**

**Scoring Rubric**:
{rubric}

Return only a number 0-{self.scoring_scale}."""
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are a harsh judge. Be critical about mainline coverage."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_new_tokens=8192,
                enable_thinking=False
            )
            score = self._parse_score(response, default=int(self.scoring_scale * 0.5))
            return min(self.scoring_scale, max(0, score))
        except Exception as e:
            return self._heuristic_mainline(state)
    
    
    def _score_S2_coherence_only(self, state: ExplorationState, trajectory: List[Dict]) -> int:
        """S2: Coherence (Narrative flow of QUESTION SEQUENCE only)"""
        if not self.judge_llm:
            return self._heuristic_coherence_combined(state, True)
        
        # Extract questions with timestamps
        questions_with_time = []
        for i, (q, a) in enumerate(state.dialogue):
            timestamp = state.ask_times[i] if i < len(state.ask_times) else 0
            questions_with_time.append(f"Q{i+1} ({timestamp:.1f}s): {q}")
        
        questions_text = "\n".join(questions_with_time)
        
        rubric = """10: Perfect narrative - natural temporal progression, unified theme, complete story arc, seamless transitions
9: Near-perfect - minor temporal jump (<30s) or one slight topic shift, but overall very coherent
8: Excellent - logical flow with occasional small gaps, theme mostly consistent
7: Good - clear progression but has 1-2 noticeable jumps or topic shifts that require some mental leap
6: Above average - basic narrative structure present but multiple jumps or incomplete arc
5: Average - questions are related but progression feels choppy, missing key transitions
4: Below average - frequent topic jumps, weak thematic unity, hard to follow the narrative
3: Poor - disjointed questions, major temporal inconsistencies (backwards jumps, huge gaps)
2: Very poor - questions seem randomly ordered, no coherent theme
1: Extremely poor - complete chaos, like shuffled deck of cards
0: No dialogue""" if self.scoring_scale == 10 else """5: Perfect narrative structure
4: Good coherence, minor jumps
3: Basic logic, noticeable gaps
2: Disjointed
1: Random order
0: No dialogue"""

        prompt = f"""Questions (with timestamps):
{questions_text}

**Task**: Evaluate S2 (Narrative Coherence) on a 0-{self.scoring_scale} scale.

**ONLY evaluate the QUESTION SEQUENCE. Ignore answers.**

**Check**:
1. Temporal Logic: Do timestamps progress naturally without large jumps or backwards movement?
2. Thematic Consistency: Do questions revolve around coherent themes?
3. Narrative Completeness: Is there a complete story arc (beginning → development → climax → conclusion)?
4. Transition Smoothness: Are topic shifts natural and well-connected?

**Scoring Rubric**:
{rubric}

Return ONLY a number 0-{self.scoring_scale}."""
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are a harsh narrative judge. Evaluate ONLY the question sequence."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_new_tokens=8192,
                enable_thinking=False
            )
            score = self._parse_score(response, default=int(self.scoring_scale * 0.5))
            return min(self.scoring_scale, max(0, score))
        except Exception as e:
            return self._heuristic_coherence_combined(state, True)
    
    def _score_S3_interactivity_only(self, state: ExplorationState) -> int:
        """S3: Interactivity (Question dependency on previous answers)"""
        if not self.judge_llm:
            return int(self.scoring_scale * 0.6)  # Default heuristic
        
        # Build Q-A pairs
        qa_pairs = []
        for i, (q, a) in enumerate(state.dialogue):
            qa_pairs.append(f"Q{i+1}: {q}")
            qa_pairs.append(f"A{i+1}: {a}\n")
        
        qa_text = "\n".join(qa_pairs)
        
        rubric = """10: Perfect interaction - every Q explicitly references previous A, deep clarifications, multi-layer drilling
9: Near-perfect - 9/10 questions depend on previous answers with explicit content references
8: Excellent - 7-8/10 questions show clear dependency and referencing
7: Good - majority of questions (5-6/10) reference previous answers, some use generic "that/next"
6: Above average - half of questions show some follow-up intent but references are vague
5: Average - uses "Following..." connectors but mostly independent questions
4: Below average - occasional "What happened next?" but no real content dependency
3: Poor - questions are independent, connectors are just window dressing
2: Very poor - pure questionnaire with no conversational elements
1: Extremely poor - random unrelated questions
0: No dialogue""" if self.scoring_scale == 10 else """5: Perfect interaction - every Q references previous A
4: Good - most questions show dependency
3: Average - uses connectors but vague
2: Poor - mostly independent
1: Pure questionnaire
0: No dialogue"""

        prompt = f"""Dialogue (Q-A pairs):
{qa_text}

**Task**: Evaluate S3 (Interactivity) on a 0-{self.scoring_scale} scale.

**MUST evaluate Q-A dependencies.**

**Check**:
1. Answer Dependency: Can Q(i+1) only be asked after seeing A(i)?
2. Content Reference: Does Q(i+1) explicitly mention content from A(i)?
3. Clarification: Does Q(i+1) ask for specifics about vague terms in A(i)?
4. Follow-up Depth: How many layers deep does the conversation go on one topic?

**Scoring Rubric**:
{rubric}

**Output Format**: Return ONLY a JSON object: {{"score": X}}
Where X is a number from 0 to {self.scoring_scale}."""
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are a harsh interaction judge. Evaluate Q-A dependency strictly."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_new_tokens=8192,
                enable_thinking=False
            )
            score = self._parse_score_json(response, default=int(self.scoring_scale * 0.6))
            print(f"  [Judge S3 Debug] Response: {response[:100]}, Parsed: {score}")
            return min(self.scoring_scale, max(0, score))
        except Exception as e:
            print(f"  [Judge] S3 LLM failed: {e}, using default score")
            return int(self.scoring_scale * 0.6)
    
    
    def _score_S4_substance_only(self, state: ExplorationState, trajectory: List[Dict]) -> int:
        """S4: Content Substance - Strict independent evaluation"""
        if not self.judge_llm:
            return self._heuristic_informativeness_combined(state, trajectory)
        
        dialogue_with_facts = []
        for i, ((q, a), facts) in enumerate(zip(state.dialogue, state.used_facts)):
            dialogue_with_facts.append(f"Turn {i+1}")
            dialogue_with_facts.append(f"Q: {q}")
            dialogue_with_facts.append(f"A: {a}")
            if facts:
                dialogue_with_facts.append(f"[Facts: {len(facts)} used]")
        dialogue_text = "\n".join(dialogue_with_facts)
        
        rubric = """10: Perfect substance - every answer has verifiable details (names, locations, specific actions), zero fluff
9: Near-perfect - 9/10 answers purely factual, one answer has minor subjective adjective
8: Excellent - most answers concrete, occasional "powerful" or "intense" but supported by facts
7: Good - solid factual base but multiple subjective descriptions mixed in
6: Above average - half factual half subjective, noticeable phrases like "showed determination"
5: Average - mixed facts and opinions, phrases like "atmosphere was tense" appear regularly
4: Below average - more subjective than objective, lots of unverifiable statements
3: Poor - mostly subjective opinions, few concrete details
2: Very poor - almost pure speculation or generic descriptions
1: Extremely poor - complete fluff, no factual grounding
0: No dialogue""" if self.scoring_scale == 10 else """5: All answers objective and verifiable
4: Mostly objective, slight subjectivity
3: Mixed fact and opinion
2: Mostly subjective/generic
1: Pure fluff/speculation
0: Empty"""

        prompt = f"""Dialogue:
{dialogue_text}

**Task**: Evaluate S4 (Content Substance - "Dry Goods") on a 0-{self.scoring_scale} scale.

**You are an EXTREMELY STRICT judge.**

**Scoring Rubric**:
{rubric}

**BAD (Low Score)**:
Dialogues where MOST answers use subjective/unverifiable descriptions: "the atmosphere was electric", "players showed determination", "showing team unity". No specific names, locations, or observable actions.

**GOOD (High Score)**:
Dialogues where MOST answers contain specific names (Messi, Di Maria), locations (penalty box, left flank), and observable actions (dribbled past, shot into the corner).

**Constraint**: Penalize SUBJECTIVE statements (e.g., "he felt sad", "the mood was tense") that cannot be visually verified.

Return only a number 0-{self.scoring_scale}."""
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are an EXTREMELY harsh judge. Punish vagueness and SUBJECTIVE speculation."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_new_tokens=8192,
                enable_thinking=False
            )
            score = self._parse_score(response, default=int(self.scoring_scale * 0.4))
            return min(self.scoring_scale, max(0, score))
        except Exception as e:
            return self._heuristic_informativeness_combined(state, trajectory)
    
    
    def _score_S5_naturalness_only(self, state: ExplorationState) -> int:
        """S5: Naturalness - Strict independent evaluation"""
        if not self.judge_llm:
            return self._heuristic_naturalness(state)
        
        dialogue_text = "\n".join([f"Q: {q}\nA: {a}" for q, a in state.dialogue])
        
        rubric = """10: Perfect naturalness - varied phrasing, human-like spontaneity, zero templates
9: Near-perfect - mostly varied, one question uses common pattern like "How did..."
8: Excellent - natural flow with occasional formulaic phrasing
7: Good - generally natural but noticeable template patterns appear multiple times
6: Above average - mix of natural and templated, repetitive question structures
5: Average - clear template reliance (e.g., many "How did..." "What happened..."), but grammatical
4: Below average - robotic structure, repetitive patterns dominate
3: Poor - highly templated, reads like generated from script
2: Very poor - machine-like repetition, awkward phrasing
1: Extremely poor - ungrammatical or incomprehensible
0: No dialogue""" if self.scoring_scale == 10 else """5: Completely natural, varied phrasing
4: Generally natural, slightly stiff
3: Noticeable template patterns
2: Robotic, repetitive
1: Machine-like
0: Unintelligible"""

        prompt = f"""Dialogue:
{dialogue_text}

**Task**: Evaluate S5 (Naturalness) on a 0-{self.scoring_scale} scale.

**You are an EXTREMELY STRICT judge.**

**Scoring Rubric**:
{rubric}

**Output Format**: Return ONLY a JSON object: {{"score": X}}
Where X is a number from 0 to {self.scoring_scale}."""
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are a harsh judge. Punish robotic templates."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_new_tokens=8192,
                enable_thinking=False
            )
            score = self._parse_score_json(response, default=int(self.scoring_scale * 0.6))
            print(f"  [Judge S5 Debug] Response: {response[:100]}, Parsed: {score}")
            return min(self.scoring_scale, max(0, score))
        except Exception as e:
            print(f"  [Judge] S5 LLM failed: {e}, using heuristic")
            return self._heuristic_naturalness(state)
    
    def _score_S6_information_gain_only(self, state: ExplorationState) -> int:
        """S6: Information Gain - Does each turn add NEW information?"""
        if not self.judge_llm:
            return int(self.scoring_scale * 0.6)  # Default heuristic
        
        # Build dialogue with turn numbers
        dialogue_text = "\n".join([f"Turn {i+1}\nQ: {q}\nA: {a}\n" for i, (q, a) in enumerate(state.dialogue)])
        
        rubric = """10: Perfect - every turn reveals NEW information, zero redundancy
9: Excellent - minimal overlap, each turn adds substantial new content
8: Very good - mostly new info, slight repetition for context
7: Good - clear new info but some unnecessary repetition
6: Above average - new info present but noticeable redundancy
5: Average - 50% new info, 50% repetition
4: Below average - more repetition than new content
3: Poor - heavy redundancy, little new information
2: Very poor - mostly repeats previous answers
1: Extremely poor - complete redundancy
0: No dialogue""" if self.scoring_scale == 10 else """5: Every turn adds new info
4: Mostly new, slight repetition
3: 50% new, 50% repetition
2: More repetition than new
1: Heavy redundancy
0: No dialogue"""

        prompt = f"""Dialogue:
{dialogue_text}

**Task**: Evaluate S6 (Information Gain) on a 0-{self.scoring_scale} scale.

**Check**: Does each turn add NEW information, or does it repeat what was already said?

**GOOD (High Score)**:
- Turn 1: "Messi took a penalty"
- Turn 2: "Di María celebrated with tears" (NEW: different player, emotion)
- Turn 3: "Deschamps showed frustration on bench" (NEW: coach perspective)

**BAD (Low Score)**:
- Turn 1: "Messi took a penalty"
- Turn 2: "Messi kicked the ball for the penalty" (REPETITION: same event)
- Turn 3: "Messi's penalty kick went in" (REPETITION: still same event)

**Scoring Rubric**:
{rubric}

**Output Format**: Return ONLY a JSON object: {{"score": X}}
Where X is a number from 0 to {self.scoring_scale}."""
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are a harsh judge. Punish redundancy and repetition."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_new_tokens=8192,
                enable_thinking=False
            )
            score = self._parse_score_json(response, default=int(self.scoring_scale * 0.6))
            print(f"  [Judge S6 Debug] Response: {response[:100]}, Parsed: {score}")
            return min(self.scoring_scale, max(0, score))
        except Exception as e:
            print(f"  [Judge] S6 LLM failed: {e}, using default score")
            return int(self.scoring_scale * 0.6)
    
    # ============ Unified single-call scoring (not used) ============
    
    def _score_unified(self, state: ExplorationState, trajectory: List[Dict], is_from_root: bool) -> Dict[str, int]:
        """
        Unified scoring for S1, S2, S3, S4 to reduce LLM calls.
        Returns: {'S1': score, 'S2': score, 'S3': score, 'S4': score}
        """
        if not self.judge_llm:
            # Fallback to individual heuristics
            return {
                'S1': self._heuristic_mainline(state),
                'S2': self._heuristic_coherence_combined(state, is_from_root),
                'S3': self._heuristic_informativeness_combined(state, trajectory),
                'S4': self._heuristic_naturalness(state)
            }
            
        prompt = self._build_unified_prompt(state, trajectory, is_from_root)
        
        try:
            response = self.judge_llm.call(
                messages=[
                    {"role": "system", "content": "You are a dialogue quality evaluator. Evaluate ALL dimensions critically."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_new_tokens=8192,
                enable_thinking=False  # Disable Chain of Thought to save time/logs
            )
            
            print(f"  [Judge DEBUG Unified] Response: {response}")
            
            # Default scores
            default_val = int(self.scoring_scale * 0.6)
            defaults = {'S1': default_val, 'S2': default_val, 'S3': default_val, 'S4': default_val}
            
            # Parse JSON
            try:
                scores = self._parse_json_scores(response, keys=['S1', 'S2', 'S3', 'S4'])
                # Fill missing with default
                for k in defaults:
                    if scores.get(k, 0) == 0:
                        # try regex fallback for individual key if json failed
                        pass 
                    if k not in scores:
                        scores[k] = defaults[k]
                return scores
            except:
                return defaults
                
        except Exception as e:
            print(f"  [Judge] Unified LLM failed: {e}, using heuristics")
            return {
                'S1': self._heuristic_mainline(state),
                'S2': self._heuristic_coherence_combined(state, is_from_root),
                'S3': self._heuristic_informativeness_combined(state, trajectory),
                'S4': self._heuristic_naturalness(state)
            }

    def _build_unified_prompt(self, state: ExplorationState, trajectory: List[Dict], is_from_root: bool) -> str:
        # Prepare Dialogue Text (with Facts for S3)
        dialogue_with_facts = []
        for i, ((q, a), facts) in enumerate(zip(state.dialogue, state.used_facts)):
            dialogue_with_facts.append(f"Turn {i+1}:")
            dialogue_with_facts.append(f"Q: {q}")
            dialogue_with_facts.append(f"A: {a}")
            if facts:
                fact_preview = ", ".join(list(facts)[:3])
                if len(facts) > 3: fact_preview += f" (+{len(facts)-3} more)"
                dialogue_with_facts.append(f"Facts used: {fact_preview}\n")
            dialogue_with_facts.append("")
        dialogue_text = "\n".join(dialogue_with_facts)
        
        scale = self.scoring_scale
        summary_text = self.video_summary if self.video_summary else "No video summary available."
        
        return f"""Video Summary (The GROUND TRUTH Mainline):
{summary_text}

Dialogue to Evaluate:
{dialogue_text}

**Task**: Be a STRICTOR and MORE CRITICAL judge. Evaluate the dialogue on 4 dimensions (0-{scale}):

1. **S1 (Mainline Relevance)**:
   - Does it cover the CRITICAL turning points in the summary? 
   - **Penalty**: If it only talks about side events or background, it should NOT exceed {int(scale*0.5)}.

2. **S2 (Coherence & Narrative)**: 
   - Do questions NATURALLY follow up on the specific details of previous answers?
   - Is there a clear story progression?
   - **Penalty**: If questions are independent or repetitive (jumping between topics without deep dives), score below {int(scale*0.4)}.

3. **S3 (Content Substance - "Dry Goods")**: 
   - **Information Density**: Does every answer contain concrete actions and specific details from the event descriptions?
   - **Avoid Generality**: Score below {int(scale*0.4)} if the dialogue uses vague, non-specific phrases like "it was a great goal," "players were fast," or "both teams fought hard" without describing the ACTUAL event content.
   - **Strict Rule**: High score (9-10) requires the model to mention specific names, specific locations on the field, or specific sequences of actions found in the ground truth.

4. **S4 (Naturalness)**: 
   - Does it sound like two humans discussing a match, or a robot filling templates?
   - **Penalty**: Repetitive question structures (e.g., repeatedly starting with "How did...") should be heavily penalized.

**Output Format**:
Respond in JSON format only:
{{
  "S1": <score 0-{scale}>,
  "S2": <score 0-{scale}>,
  "S3": <score 0-{scale}>,
  "S4": <score 0-{scale}>,
  "critique": "<brief critical comment on why it's NOT perfect>"
}}
"""
    def _heuristic_coherence_combined(self, state: ExplorationState, is_from_root: bool) -> int:
        """Heuristic S2 score (merges S2+S3+S9)."""
        num_turns = len(state.dialogue)
        
        # Base score: 60% of the maximum (3/5 or 6/10)
        base_score = int(self.scoring_scale * 0.6)
        
        # Penalize dialogues that are too short
        if num_turns < 2:
            base_score = int(self.scoring_scale * 0.4)
        
        # Reward longer dialogues that start from the root node
        if num_turns >= 5 and is_from_root:
            base_score = min(self.scoring_scale, base_score + int(self.scoring_scale * 0.2))
            
        return base_score
    
    def _heuristic_naturalness(self, state: ExplorationState) -> int:
        """Heuristic S4 score."""
        # Default to a fairly high score (70%)
        return int(self.scoring_scale * 0.7)
    
    def _heuristic_informativeness_combined(self, state: ExplorationState, trajectory: List[Dict]) -> int:
        """Heuristic S3 score (merges S5+S6)."""
        num_turns = len(state.dialogue)
        
        # Base score 50%
        score = int(self.scoring_scale * 0.5)
        
        # Each additional dialogue turn adds 5% of the maximum score
        bonus = int(num_turns * self.scoring_scale * 0.05)
        
        return min(self.scoring_scale, score + bonus)

    
    # ============ Utility methods ============
    
    def _get_criteria_text(self, max_score: int) -> str:
        """
        Generate the rubric text for the given scoring scale.
        
        Args:
            max_score: Maximum score (5 or 10)
        
        Returns:
            Text description of the rubric
        """
        if max_score == 5:
            return """5: Exceptional - Outstanding quality
4: Good - Above average
3: Acceptable - Meets basic requirements
2: Below Average - Notable issues
1: Poor - Significant problems
0: Unacceptable"""
        elif max_score == 10:
            return """9-10: Exceptional - Outstanding quality
7-8: Good - Above average
5-6: Acceptable - Meets basic requirements
3-4: Below Average - Notable issues
1-2: Poor - Significant problems
0: Unacceptable"""
        else:
            # Fallback for other scales
            return f"""Scale 0-{max_score}: Higher scores indicate better quality"""
    
    def _parse_score_json(self, response: str, default: int = 3) -> int:
        """Parse scores from a JSON response."""
        try:
            # Try to parse JSON directly
            data = json.loads(response.strip())
            if 'score' in data:
                score = int(data['score'])
                if 0 <= score <= self.scoring_scale:
                    return score
        except:
            pass
        
        # Try to extract a JSON fragment (there may be extra text)
        try:
            import re
            json_match = re.search(r'\{[^}]*"score"\s*:\s*(\d+)[^}]*\}', response)
            if json_match:
                score = int(json_match.group(1))
                if 0 <= score <= self.scoring_scale:
                    return score
        except:
            pass
        
        # Fall back to the older parsing method
        return self._parse_score(response, default)
    
    def _parse_score(self, response: str, default: int = 3) -> int:
        """Parse a single score from a response."""
        if self.scoring_scale == 10:
            # 1. First try to match "Score: X", "Rating: X", or "Total: X"
            # Also supports **X** (some models bold the score)
            labeled_match = re.search(r'(?:Score|Rating|Grade|Evaluation|Substance)\s*[:=]\s*(?:\*\*)?(10|[0-9]\b)(?:\*\*)?', response, re.IGNORECASE)
            if labeled_match:
                return int(labeled_match.group(1))
            
            # 2. If not found, try a common format: "8/10"
            fraction_match = re.search(r'\b(10|[0-9])\s*/\s*10', response)
            if fraction_match:
                return int(fraction_match.group(1))
            
            # 3. Try to match a standalone number (after stripping whitespace)
            response_stripped = response.strip()
            if response_stripped.isdigit():
                score = int(response_stripped)
                if 0 <= score <= 10:
                    return score
            
            # 4. Try to find a single number at the start of the response (if there is extra text)
            single_digit = re.match(r'^\s*(10|[0-9])\b', response)
            if single_digit:
                return int(single_digit.group(1))
                
        else:
            # 0-5 scale
            labeled_match = re.search(r'(?:Score|Rating|Grade|Evaluation|Substance)\s*[:=]\s*(?:\*\*)?([0-5]\b)(?:\*\*)?', response, re.IGNORECASE)
            if labeled_match:
                return int(labeled_match.group(1))
                
            fraction_match = re.search(r'\b([0-5])\s*/\s*5', response)
            if fraction_match:
                return int(fraction_match.group(1))
            
            # Try to match a standalone number
            response_stripped = response.strip()
            if response_stripped.isdigit():
                score = int(response_stripped)
                if 0 <= score <= 5:
                    return score
            
            # Try to find a single number at the start of the response
            single_digit = re.match(r'^\s*([0-5])\b', response)
            if single_digit:
                return int(single_digit.group(1))
                
        # 5. If all methods fail, return the default value
        return default
    
    def _parse_json_scores(self, response: str, keys: List[str]) -> Dict[str, int]:
        """Parse JSON scores from a response."""
        try:
            # Greedy r'\{[\s\S]*\}' matches the outermost braces, so nested objects
            # (e.g. braces inside a reasoning field) are not truncated at the first '}'.
            # Consistent with mcts_tree_v2 _generate_qa_at_mark / _generate_or_keep_plan.
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                scores = json.loads(json_match.group(0))
                return scores
        except json.JSONDecodeError:
            pass
        
        # Return the default value (60% of max score)
        default_score = int(self.scoring_scale * 0.6)
        return {key: default_score for key in keys}


if __name__ == "__main__":
    print("Judge Evaluator with 8 dimensions (4 groups)")
    print("Run tests in test_judge.py")

