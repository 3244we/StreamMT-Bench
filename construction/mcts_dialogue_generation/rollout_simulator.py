"""
Rollout simulator: runs a single MCTS rollout and produces a complete dialogue.

Implements Section 9.4 of the design doc: Simulation (Rollout).
Integrates:
- Data loading
- Subgraph extraction
- Prompt construction
- LLM calls
- Action execution
- Budget management
"""

import json
import copy
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from data_structures import (
    NodeID, ExplorationState, Action, ActionType, DialogueAction
)
from data_loader import VideoEventGraph
from subgraph_extractor import extract_k_hop_subgraph, compute_delta_facts
from llm_prompts import PolicyPromptBuilder, JudgePromptBuilder
from llm_interface import LLMInterface
from action_executor import ActionExecutor, BudgetManager


@dataclass
class RolloutConfig:
    """Rollout configuration parameters."""
    # Budget parameters
    B_total: int = 60          # Total step budget
    B_noask: int = 15          # Budget of consecutive steps without ASK
    B_backtrack: int = 20      # Backtrack budget
    max_dialogue_turns: int = 10  # Maximum number of dialogue turns
    
    # Subgraph parameters
    k_hop: int = 2             # Number of subgraph hops
    max_triples: int = 30      # Maximum number of triples in the subgraph
    max_tokens_subgraph: int = 512  # Maximum subgraph tokens
    
    # LLM parameters (greedy decoding)
    policy_temperature: float = 0.0  # Greedy decoding (deterministic output)
    policy_max_tokens: int = 8192    # Larger token limit
    judge_temperature: float = 0.0   # Judge also uses greedy decoding
    judge_max_tokens: int = 8192     # Larger token limit
    
    # Miscellaneous
    max_dialogue_context: int = 3  # Number of recent dialogue turns shown in the prompt
    min_delta_for_ask: int = 3     # Minimum delta size that forces an ASK


class RolloutSimulator:
    """
    Rollout simulator.
    Runs one complete rollout from a given start node and produces a dialogue sequence.
    """
    
    def __init__(
        self,
        graph: VideoEventGraph,
        policy_llm: LLMInterface,
        judge_llm: Optional[LLMInterface] = None,
        config: Optional[RolloutConfig] = None,
        global_summary: Optional[str] = None
    ):
        """
        Args:
            graph: Video event graph
            policy_llm: Policy LLM
            judge_llm: Judge LLM (falls back to policy_llm if not provided)
            config: Configuration parameters
            global_summary: Global video summary (used by the Judge for the S1 Mainline dimension)
        """
        self.graph = graph
        self.policy_llm = policy_llm
        self.judge_llm = judge_llm or policy_llm
        self.config = config or RolloutConfig()
        
        # Components
        self.executor = ActionExecutor(graph)
        self.budget_manager = BudgetManager(
            B_total=self.config.B_total,
            B_noask=self.config.B_noask,
            B_backtrack=self.config.B_backtrack,
            max_dialogue_turns=self.config.max_dialogue_turns
        )
        self.policy_prompt_builder = PolicyPromptBuilder(graph)
        self.judge_prompt_builder = JudgePromptBuilder(
            graph,
            global_summary=global_summary or graph.overall_narrative or ""
        )
    
    def run_rollout(
        self,
        start_node: NodeID,
        verbose: bool = True
    ) -> Dict:
        """
        Run one complete rollout.
        
        Args:
            start_node: Start node
            verbose: Whether to print detailed information
        
        Returns:
            Dict containing the dialogue, trajectory, scores, etc.
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"Starting Rollout: {start_node}")
            print(f"{'='*60}")
        
        # 1. Initialize state
        # Note: t_seen is the "observed video time (seconds)", not an event_id. Semantically,
        # a question can only be asked after the current event has been watched, so it is initialized to the end time of the start event.
        start_event = self.graph.get_event(start_node.event_id)
        start_t_seen = float(start_event.end) if start_event is not None else 0.0
        state = ExplorationState(
            current_node=start_node,
            current_event=start_node.event_id,
            t_seen=start_t_seen
        )
        
        trajectory = []  # Recorded trajectory
        step = 0
        
        # 2. Main loop: repeat steps until termination
        while True:
            step += 1
            if verbose:
                print(f"\n--- Step {step} ---")
                print(f"Current: {state.current_node}, t_seen={state.t_seen}, dialogue_turns={state.ask_count}")
            
            # 2.1 Check budget
            can_continue, reason = self.budget_manager.check_budget(state)
            if not can_continue:
                if verbose:
                    print(f"Termination reason: {reason}")
                break
            
            # 2.2 Build policy input
            policy_input = self._build_policy_input(state)
            if policy_input is None:
                if verbose:
                    print("Cannot build Policy input, terminating")
                break
            
            # 2.3 Call the LLM policy
            try:
                action = self._call_policy(policy_input, state, verbose=verbose)
            except Exception as e:
                if verbose:
                    print(f"Policy call failed: {e}")
                break
            
            # 2.4 Check for STOP
            if action.dialogue_action == DialogueAction.STOP:
                if verbose:
                    print("Policy chose STOP, ending rollout")
                trajectory.append({
                    "step": step,
                    "action": "STOP",
                    "state": str(state.current_node)
                })
                break
            
            # 2.5 Execute the action
            success, message = self.executor.execute_action(state, action)
            if verbose:
                print(f"Execution result: {message}")
            
            if not success:
                # **Critical: an execution failure must terminate the rollout**
                # Hard-coded checks already apply fallbacks at parse time, so an exec failure indicates a serious problem.
                # Continuing with an unchanged state would loop forever at the same position.
                print(f"  [Execution Failed] {message}", flush=True)
                print(f"  [Terminating Rollout] Cannot continue from failed state.", flush=True)
                break  # Terminate the rollout immediately
            
            # 2.6 Record trajectory
            trajectory.append({
                "step": step,
                "exploration_action": action.exploration_action.value,
                "dialogue_action": action.dialogue_action.value,
                "target": str(action.target_node or action.target_event),
                "state_after": str(state.current_node),
                "ask_count": state.ask_count,
                "reasoning": action.reasoning[:100] if action.reasoning else ""
            })
        
        # 3. Rollout finished; call the Judge for evaluation
        if verbose:
            print(f"\n{'='*60}")
            print(f"Rollout finished: {step} steps, {state.ask_count} dialogue turns generated")
            print(f"{'='*60}")
        
        judge_result = self._call_judge(state, trajectory, verbose=verbose)
        
        # 4. Return results
        result = {
            "start_node": str(start_node),
            "dialogue": state.dialogue,
            "ask_times": state.ask_times,
            "used_facts": state.used_facts,
            "trajectory": trajectory,
            "final_state": state.to_dict(),
            "judge_result": judge_result,
            "reward": judge_result.get("reward_normalized", 0.0)
        }
        
        return result
    
    def _build_policy_input(self, state: ExplorationState) -> Optional[Dict]:
        """Build the policy input."""
        try:
            # 1. Extract the k-hop subgraph
            subgraph = extract_k_hop_subgraph(
                self.graph,
                state.current_node,
                k=self.config.k_hop,
                max_triples=self.config.max_triples,
                max_tokens=self.config.max_tokens_subgraph
            )
            
            # 2. Compute delta
            delta_info = compute_delta_facts(subgraph, state.facts_exposed)
            
            # 3. Get candidate actions
            move_candidates = self.graph.get_move_candidates(
                state.current_node,
                max_count=10
            )
            
            jump_candidates = None
            if self.graph.is_core_entity(state.current_node.entity):
                jump_candidates = self.graph.get_jump_candidates(
                    state.current_node.entity,
                    state.current_event
                )
            
            # 4. Check whether backtracking is possible (needs at least 2 nodes: the current node and a parent to return to)
            can_backtrack = len(state.forward_stack) > 1
            
            # 5. Get high-importance unvisited events (currently disabled)
            # visited_event_ids = {node.event_id for node in state.forward_stack}
            # high_importance_unvisited = []
            
            # # Iterate over all events to find high-importance events not on the path
            # for eid, event in self.graph.events.items():
            #     if eid not in visited_event_ids:
            #         importance = getattr(event, 'importance_score', 0.5)
            #         if importance >= 0.7:  # High-importance threshold
            #             high_importance_unvisited.append({
            #                 'event_id': eid,
            #                 'title': event.title,
            #                 'importance': importance,
            #                 'time': event.start
            #             })
            
            # # Sort by importance in descending order
            # high_importance_unvisited.sort(key=lambda x: x['importance'], reverse=True)
            
            return {
                "state": state,
                "subgraph": subgraph,
                "delta_info": delta_info,
                "move_candidates": move_candidates,
                "jump_candidates": jump_candidates,
                "can_backtrack": can_backtrack
                # "high_importance_unvisited_events": high_importance_unvisited[:10]  # Limit the number shown
            }
            
        except Exception as e:
            print(f"Failed to build policy input: {e}")
            return None
    
    def _call_policy(
        self,
        policy_input: Dict,
        state: ExplorationState,
        verbose: bool = False
    ) -> Action:
        """
        Call the policy LLM to decide the next action.
        
        **Policy LLM responsibilities**:
        - Analyze the current graph state, dialogue history, and candidate actions
        - Decide the exploration action: MOVE/JUMP/BACKTRACK
        - Decide the dialogue action: ASK/CONTINUE/STOP
        - **Does not generate Q&A content**: only returns action types
        
        **Note**:
        - Not used inside MCTS (MCTS enumerates all actions)
        - Only used for plain rollout simulation (not MCTS search)
        
        Args:
            policy_input: Information including the state and candidate actions
            state: Current exploration state
            verbose: Whether to print detailed information
        
        Returns:
            Action object (without question/answer)
        """
        # 1. Build the prompt
        prompt = self.policy_prompt_builder.build_prompt(
            **policy_input,
            max_dialogue_context=self.config.max_dialogue_context
        )
        
        messages = self.policy_prompt_builder.format_for_llm(prompt)
        
        # 2. Call the LLM (with retries)
        response_text = self.policy_llm.call_with_retry(
            messages=messages,
            temperature=self.config.policy_temperature,
            max_new_tokens=8192,
            max_retries=3
        )
        
        if verbose:
            print(f"Policy response: {response_text[:200]}...")
        
        # 3. Parse the JSON response
        action = self._parse_policy_response(
            response_text,
            policy_input,
            state
        )
        
        return action
    
    def _parse_policy_response(
        self,
        response_text: str,
        policy_input: Dict,
        state: ExplorationState
    ) -> Action:
        """
        Parse the policy's JSON response.
        
        Handles:
        - JSON extraction (strip markdown code fences)
        - Field validation
        - Default value filling
        """
        # Try to extract JSON
        response_text = response_text.strip()
        
        # Strip possible markdown code fences
        if response_text.startswith("```"):
            lines = response_text.split("\n")
            response_text = "\n".join(lines[1:-1])  # Strip the leading/trailing ```
        
        try:
            parsed = json.loads(response_text)
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}, using default action")
            # Return the default action: CONTINUE
            return Action(
                exploration_action=ActionType.MOVE if policy_input["move_candidates"] else ActionType.BACKTRACK,
                dialogue_action=DialogueAction.CONTINUE,
                target_node=policy_input["move_candidates"][0][0] if policy_input["move_candidates"] else None
            )
        
        # Parse exploration_action
        exploration_str = parsed.get("exploration_action", "CONTINUE").upper()
        if exploration_str == "MOVE":
            exploration_action = ActionType.MOVE
        elif exploration_str == "JUMP":
            exploration_action = ActionType.JUMP
        elif exploration_str == "BACKTRACK":
            exploration_action = ActionType.BACKTRACK
        else:
            exploration_action = ActionType.MOVE
        
        # Parse dialogue_action
        dialogue_str = parsed.get("dialogue_action", "CONTINUE").upper()
        if dialogue_str == "ASK":
            dialogue_action = DialogueAction.ASK
        elif dialogue_str == "STOP":
            dialogue_action = DialogueAction.STOP
        else:
            dialogue_action = DialogueAction.CONTINUE
        
        # Parse target
        target_node = None
        target_event = None
        
        action_target = parsed.get("action_target", "")
        
        # **Hard-coded check 1: MOVE**
        if exploration_action == ActionType.MOVE:
            if not policy_input.get("move_candidates"):
                print(f"    [HARD CHECK FAILED] MOVE but no move_candidates. Fallback to BACKTRACK.", flush=True)
                exploration_action = ActionType.BACKTRACK
            else:
                # Match strictly first, then fall back to exact entity equality (when the target
                # string contains only the entity name). A substring match would wrongly
                # match e.g. "John" against "Johnson@E5".
                target_str = (action_target or "").strip()
                parsed_entity_only = target_str.rsplit("@E", 1)[0] if "@E" in target_str else target_str
                for cand_node, _ in policy_input["move_candidates"]:
                    if str(cand_node) == target_str:
                        target_node = cand_node
                        break
                if target_node is None and parsed_entity_only:
                    for cand_node, _ in policy_input["move_candidates"]:
                        if cand_node.entity == parsed_entity_only:
                            target_node = cand_node
                            break
                if target_node is None:
                    # Default to the first candidate
                    target_node = policy_input["move_candidates"][0][0]
        
        # **Hard-coded check 2: JUMP**
        elif exploration_action == ActionType.JUMP:
            jump_cands = policy_input.get("jump_candidates")
            if not jump_cands or (not jump_cands.get('backward') and not jump_cands.get('forward')):
                # Not a core entity or no candidates: JUMP is not allowed
                print(f"    [HARD CHECK FAILED] JUMP but no candidates (non-core entity). Fallback to MOVE.", flush=True)
                exploration_action = ActionType.MOVE
                if policy_input.get("move_candidates"):
                    target_node = policy_input["move_candidates"][0][0]
                else:
                    # MOVE is also unavailable; fall back to BACKTRACK
                    exploration_action = ActionType.BACKTRACK
            else:
                # **Build the correct target_node (same entity, different event)**
                # The target should be an event ID
                try:
                    target_event_id = int(action_target)
                except:
                    # Try to pick one from jump_candidates
                    forward = jump_cands.get("forward", [])
                    backward = jump_cands.get("backward", [])
                    if forward:
                        target_event_id = forward[0]
                    elif backward:
                        target_event_id = backward[0]
                    else:
                        target_event_id = None
                
                # Build target_node from current_entity
                if target_event_id is not None:
                    current_entity = state.current_node.entity
                    target_node = NodeID(current_entity, target_event_id)
        
        # **Hard-coded check 3: BACKTRACK**
        elif exploration_action == ActionType.BACKTRACK:
            can_backtrack = policy_input.get("can_backtrack", False)
            if not can_backtrack:
                print(f"    [HARD CHECK FAILED] BACKTRACK but cannot backtrack. Fallback to MOVE.", flush=True)
                exploration_action = ActionType.MOVE
                if policy_input.get("move_candidates"):
                    target_node = policy_input["move_candidates"][0][0]
            # BACKTRACK needs no target; it is handled by the executor
        
        # ASK-related fields
        question = parsed.get("user_question")
        answer = parsed.get("assistant_answer")
        used_fact_ids = parsed.get("used_fact_ids", [])
        reasoning = parsed.get("reasoning", "")
        
        return Action(
            exploration_action=exploration_action,
            dialogue_action=dialogue_action,
            target_node=target_node,
            question=question,
            answer=answer,
            used_fact_ids=used_fact_ids,
            reasoning=reasoning
        )
    
    def _call_judge(
        self,
        state: ExplorationState,
        trajectory: List[Dict],
        verbose: bool = False
    ) -> Dict:
        """
        Call the Judge LLM to evaluate dialogue quality.
        
        Returns:
            Evaluation result dict
        """
        if state.ask_count == 0:
            # No dialogue was generated
            return {
                "gate": {
                    "G1_streaming": {"pass": False, "reason": "No dialogue"},
                    "G2_grounded": {"pass": False},
                    "G3_structure": {"pass": False}
                },
                "scores": {},
                "final_reward": 0,
                "reward_normalized": 0.0,
                "notes": "No dialogue was generated"
            }
        
        try:
            # 1. Build the Judge prompt
            trajectory_summary = self._format_trajectory_summary(trajectory)
            prompt = self.judge_prompt_builder.build_prompt(
                state=state,
                trajectory_summary=trajectory_summary
            )
            
            messages = self.judge_prompt_builder.format_for_llm(prompt)
            
            # 2. Call the Judge LLM
            response_text = self.judge_llm.call_with_retry(
                messages=messages,
                temperature=self.config.judge_temperature,
                max_new_tokens=8192,
                max_retries=3
            )
            
            if verbose:
                print(f"\nJudge response: {response_text[:300]}...")
            
            # 3. Parse the response
            result = self.judge_prompt_builder.parse_judge_response(response_text)
            
            return result
            
        except Exception as e:
            print(f"Judge call failed: {e}")
            return {
                "gate": {"G1_streaming": {"pass": False}, "G2_grounded": {"pass": False}, "G3_structure": {"pass": False}},
                "scores": {},
                "final_reward": 0,
                "reward_normalized": 0.0,
                "notes": f"Judge failed: {str(e)}"
            }
    
    def _format_trajectory_summary(self, trajectory: List[Dict]) -> str:
        """Format a trajectory summary."""
        lines = ["Exploration trajectory:"]
        for item in trajectory[:10]:  # Show only the first 10 steps
            step = item["step"]
            exp_action = item.get("exploration_action", "?")
            dial_action = item.get("dialogue_action", "?")
            lines.append(f"  Step {step}: {exp_action} -> {dial_action}")
        if len(trajectory) > 10:
            lines.append(f"  ... ({len(trajectory)} steps in total)")
        return "\n".join(lines)


if __name__ == "__main__":
    # Test the rollout simulator
    import sys
    from data_loader import VideoEventGraph
    from llm_interface import create_llm
    
    print("="*60)
    print("Testing the rollout simulator")
    print("="*60)
    
    # 1. Load data (path to a KG output directory, given on the command line)
    if len(sys.argv) < 2:
        sys.exit("Usage: python rollout_simulator.py <kg_data_dir>")
    data_dir = sys.argv[1]
    graph = VideoEventGraph.load_from_directory(data_dir)
    
    # 2. Create LLMs (mock LLM for testing)
    policy_llm = create_llm("mock")
    judge_llm = create_llm("mock")
    
    # 3. Create the simulator
    config = RolloutConfig(
        B_total=30,  # Smaller budget for testing
        B_noask=10,
        max_dialogue_turns=5
    )
    
    simulator = RolloutSimulator(
        graph=graph,
        policy_llm=policy_llm,
        judge_llm=judge_llm,
        config=config
    )
    
    # 4. Run the rollout
    start_node = NodeID("Lionel Messi", 5)
    result = simulator.run_rollout(start_node, verbose=True)
    
    # 5. Show results
    print("\n" + "="*60)
    print("Rollout results")
    print("="*60)
    print(f"Dialogue turns: {len(result['dialogue'])}")
    print(f"Total steps: {len(result['trajectory'])}")
    print(f"Final reward: {result['reward']:.3f}")
    print(f"\nGenerated dialogue:")
    for i, (q, a) in enumerate(result['dialogue'], 1):
        print(f"\n[Turn {i}]")
        print(f"Q: {q}")
        print(f"A: {a}")

