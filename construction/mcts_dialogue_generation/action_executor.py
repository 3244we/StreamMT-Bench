"""
Action execution engine: executes exploration actions and updates the state.

Action definitions (design doc Ch. 2):
- MOVE: move to an adjacent node within the current event
- JUMP: cross-event jump (core entities only)
- BACKTRACK: go back to the previous node
"""

from typing import Optional, Tuple
from data_structures import (
    ExplorationState, NodeID, Action, ActionType, DialogueAction
)
from data_loader import VideoEventGraph


class ActionExecutor:
    """
    Action executor.
    Executes exploration actions and updates the state.
    """
    
    def __init__(self, graph: VideoEventGraph):
        self.graph = graph
    
    def execute_action(
        self, 
        state: ExplorationState, 
        action: Action
    ) -> Tuple[bool, str]:
        """
        Execute an action and update the state.
        
        Args:
            state: current state (modified in place)
            action: action to execute
        
        Returns:
            (success flag, error or success message)
        """
        # 1. Execute the exploration action
        success, message = self._execute_exploration_action(state, action)
        if not success:
            return False, message
        
        # 2. Execute the dialogue control
        if action.dialogue_action == DialogueAction.ASK:
            return self._execute_ask(state, action)
        elif action.dialogue_action == DialogueAction.CONTINUE:
            state.continuous_no_ask += 1
            return True, "CONTINUE: keep exploring"
        elif action.dialogue_action == DialogueAction.STOP:
            return True, "STOP: end exploration"
        else:
            return False, f"Unknown dialogue action: {action.dialogue_action}"
    
    def _execute_exploration_action(
        self,
        state: ExplorationState,
        action: Action
    ) -> Tuple[bool, str]:
        """Execute an exploration action (MOVE/JUMP/BACKTRACK)."""
        
        if action.exploration_action == ActionType.MOVE:
            return self._execute_move(state, action.target_node)
        
        elif action.exploration_action == ActionType.JUMP:
            return self._execute_jump(state, action.target_node)
        
        elif action.exploration_action == ActionType.BACKTRACK:
            return self._execute_backtrack(state)
        
        else:
            return False, f"Unknown exploration action: {action.exploration_action}"
    
    def _execute_move(
        self,
        state: ExplorationState,
        target_node: Optional[NodeID]
    ) -> Tuple[bool, str]:
        """
        Execute MOVE: move within the current event.
        
        Constraints (design doc Sec. 2.1):
        - the target node must be in the same event as the current node
        - cannot move to an already-visited node (cycle check)
        """
        if target_node is None:
            return False, "MOVE: target node is empty"
        
        # Check that it is the same event
        if target_node.event_id != state.current_event:
            return False, f"MOVE: target node {target_node} is not in the current event {state.current_event}"
        
        # Check for cycles
        if not state.can_move_to(target_node):
            return False, f"MOVE: moving to {target_node} would create a cycle"
        
        # **Graph connectivity check**: the target must be a neighbor of the current node
        move_candidates = self.graph.get_move_candidates(state.current_node, max_count=50)
        valid_targets = {cand_node for cand_node, _ in move_candidates}
        
        if target_node not in valid_targets:
            return False, f"MOVE: {target_node} is not connected to the current node {state.current_node} in the graph (no linking triple)"
        
        # Verify that the event and entity exist (double check)
        event = self.graph.get_event(target_node.event_id)
        if not event:
            return False, f"MOVE: event {target_node.event_id} does not exist"
        
        entities = event.get_entities()
        if target_node.entity not in entities:
            return False, f"MOVE: entity {target_node.entity} is not in event {target_node.event_id}"
        
        # Move (t_seen is monotonically updated with the target event end time)
        state.move_to(target_node, event_end_time=float(event.end))
        
        return True, f"MOVE: moved to {target_node}"
    
    def _execute_jump(
        self,
        state: ExplorationState,
        target: Optional[NodeID | int]
    ) -> Tuple[bool, str]:
        """
        Execute JUMP: cross-event jump.

        Constraints (design doc Sec. 2.1; naming matches mcts_tree_v2._jump_event_window:
        backward = into the past (smaller event_id), forward = into the future (larger event_id)):
        - the current node must be a core entity
        - backward (e2 < e): only the 5 most recent events (e - e2 <= 5)
        - forward  (e2 > e): candidates are the nearest N future events; not limited here,
          the candidate enumeration (_jump_event_window) narrows them
        - the target event must contain this core entity
        """
        if target is None:
            return False, "JUMP: target is empty"

        # The parse stage should already have built a proper NodeID.
        if not isinstance(target, NodeID):
            return False, f"JUMP: target must be a NodeID, got {type(target)}"

        current_entity = state.current_node.entity
        current_event = state.current_event

        # The current entity must be a core entity (only core entities may JUMP; others can only MOVE)
        if not self.graph.is_core_entity(current_entity):
            return False, f"JUMP: {current_entity} is not a core entity, cannot JUMP"

        target_entity = target.entity
        target_event_id = target.event_id

        # JUMP only follows a shared-entity link: the same core entity in another event.
        # Cross-entity jumps are rejected (consistent with mcts_tree_v2 candidate enumeration).
        if target_entity != current_entity:
            return False, (
                f"JUMP: target entity {target_entity} differs from current entity {current_entity}; JUMP can only go to another event of the same entity"
            )

        # Check JUMP direction and distance constraints (backward = past, forward = future)
        if target_event_id < current_event:
            # backward JUMP: into the past, at most 5 events
            if current_event - target_event_id > 5:
                return False, f"JUMP backward: jump distance {current_event - target_event_id} exceeds 5"
        elif target_event_id == current_event:
            return False, "JUMP: cannot jump to the current event (use MOVE)"
        # forward JUMP: into the future, not limited here (narrowed by candidate enumeration)

        # The target event must exist
        target_event = self.graph.get_event(target_event_id)
        if not target_event:
            return False, f"JUMP: target event {target_event_id} does not exist"

        # The target entity must actually appear in the target event
        target_entity_events = self.graph.get_entity_events(target_entity)
        if target_event_id not in target_entity_events:
            return False, f"JUMP: {target_entity} is not in event {target_event_id}"

        # Cycle check
        if not state.can_move_to(target):
            return False, f"JUMP: jumping to {target} would create a cycle"

        # Jump (t_seen is monotonically updated with the target event end time)
        state.move_to(target, event_end_time=float(target_event.end))

        return True, f"JUMP: jumped to {target}"
    
    def _execute_backtrack(self, state: ExplorationState) -> Tuple[bool, str]:
        """
        Execute BACKTRACK: go back to the previous node.
        
        Constraints (design doc Sec. 2.1):
        - there must be a node to go back to (stack depth > 1)
        - the parent must be a valid predecessor of the current node
        - backtracking is not subject to the cycle check
        - t_seen is unchanged
        """
        if len(state.forward_stack) <= 1:
            return False, "BACKTRACK: already at the start, cannot backtrack"
        
        # **Graph connectivity check**: validate the parent node
        parent_node = state.forward_stack[-2]  # second-to-last entry is the parent
        current_node = state.current_node
        
        # Same event: they must be connected; different events (from a JUMP): backtrack is allowed
        if parent_node.event_id == current_node.event_id:
            move_candidates = self.graph.get_move_candidates(parent_node, max_count=50)
            valid_children = {cand for cand, _ in move_candidates}
            if current_node not in valid_children:
                return False, f"BACKTRACK: parent node {parent_node} is not connected to the current node {current_node}"
        
        # Backtrack
        success = state.backtrack()
        if not success:
            return False, "BACKTRACK: backtrack failed"
        
        return True, f"BACKTRACK: backtracked to {state.current_node}"
    
    def _execute_ask(
        self,
        state: ExplorationState,
        action: Action
    ) -> Tuple[bool, str]:
        """
        Execute ASK: produce one dialogue turn.
        
        Requirements:
        - question, answer and used_fact_ids must be provided
        """
        if not action.question or not action.answer:
            return False, "ASK: missing question or answer"
        
        if action.used_fact_ids is None:
            action.used_fact_ids = []
        
        # Append the dialogue turn
        state.add_dialogue_turn(
            question=action.question,
            answer=action.answer,
            used_fact_ids=action.used_fact_ids
        )
        
        return True, f"ASK: generated dialogue turn {state.ask_count}"
    
    def validate_action(
        self,
        state: ExplorationState,
        action: Action
    ) -> Tuple[bool, str]:
        """
        Check whether an action is executable (check only, no execution).
        
        Returns:
            (is_valid, reason)
        """
        # Test on a copy of the state
        import copy
        test_state = copy.deepcopy(state)
        
        return self.execute_action(test_state, action)


class BudgetManager:
    """
    Budget manager.
    Tracks and checks the budget limits (design doc Ch. 8).
    """
    
    def __init__(
        self,
        B_total: int = 60,
        B_noask: int = 15,
        B_backtrack: int = 20,
        max_dialogue_turns: int = 10
    ):
        self.B_total = B_total          # total step budget
        self.B_noask = B_noask          # consecutive no-ASK budget
        self.B_backtrack = B_backtrack  # backtrack budget
        self.max_dialogue_turns = max_dialogue_turns  # max dialogue turns
    
    def check_budget(self, state: ExplorationState) -> Tuple[bool, str]:
        """
        Check whether the budget is exhausted.
        
        Returns:
            (can_continue, termination_reason)
        """
        # 1. Hard cap on dialogue turns
        if state.ask_count >= self.max_dialogue_turns:
            return False, f"Reached max dialogue turns {self.max_dialogue_turns}"
        
        # 2. Total step budget
        if state.step_count >= self.B_total:
            return False, f"Reached total step budget {self.B_total}"
        
        # 3. Consecutive no-ASK budget
        if state.continuous_no_ask >= self.B_noask:
            return False, f"No dialogue generated for {self.B_noask} consecutive steps"
        
        # 4. Backtrack budget
        if state.backtrack_count >= self.B_backtrack:
            return False, f"Reached backtrack budget {self.B_backtrack}"
        
        return True, "Budget sufficient"
    
    def should_force_ask(self, state: ExplorationState, delta_size: int) -> bool:
        """
        Decide whether to force an ASK.
        
        Forces a dialogue turn when the consecutive no-ASK count nears its limit and there is new information.
        """
        if state.continuous_no_ask >= self.B_noask - 2:
            # close to the limit
            if delta_size >= 3:
                # enough new information
                return True
        return False


if __name__ == "__main__":
    # Action-execution smoke test. Usage: python action_executor.py <key_triples_dir>
    import sys
    from data_loader import VideoEventGraph
    from data_structures import NodeID, ExplorationState, Action, ActionType, DialogueAction
    
    print("="*60)
    print("Testing the action execution engine")
    print("="*60)
    
    # Load data
    data_dir = sys.argv[1]
    graph = VideoEventGraph.load_from_directory(data_dir)
    
    # Create the executor
    executor = ActionExecutor(graph)
    
    # Test 1: MOVE
    print("\nTest 1: MOVE")
    print("-"*60)
    
    start_node = NodeID("Argentina", 1)
    state = ExplorationState(current_node=start_node, current_event=1, t_seen=1)
    
    # Get MOVE candidates
    move_candidates = graph.get_move_candidates(start_node)
    if move_candidates:
        target, relation = move_candidates[0]
        print(f"Current node: {state.current_node}")
        print(f"Trying MOVE to: {target} (via {relation})")
        
        action = Action(
            exploration_action=ActionType.MOVE,
            dialogue_action=DialogueAction.CONTINUE,
            target_node=target
        )
        
        success, message = executor.execute_action(state, action)
        print(f"Result: {message}")
        print(f"New node: {state.current_node}")
    else:
        print("No MOVE candidates")
    
    # Test 2: JUMP
    print("\nTest 2: JUMP")
    print("-"*60)
    
    messi_node = NodeID("Lionel Messi", 5)
    state2 = ExplorationState(current_node=messi_node, current_event=5, t_seen=5)
    
    jump_candidates = graph.get_jump_candidates("Lionel Messi", 5)
    if jump_candidates['forward']:
        target_event = jump_candidates['forward'][0]
        print(f"Current node: {state2.current_node}")
        print(f"Trying JUMP to: Event {target_event}")
        
        action = Action(
            exploration_action=ActionType.JUMP,
            dialogue_action=DialogueAction.CONTINUE,
            target_event=target_event
        )
        
        success, message = executor.execute_action(state2, action)
        print(f"Result: {message}")
        print(f"New node: {state2.current_node}")
        print(f"t_seen: {state2.t_seen}")
    else:
        print("No JUMP candidates")
    
    # Test 3: BACKTRACK
    print("\nTest 3: BACKTRACK")
    print("-"*60)
    
    if len(state2.forward_stack) > 1:
        print(f"Current stack: {[str(n) for n in state2.forward_stack]}")
        
        action = Action(
            exploration_action=ActionType.BACKTRACK,
            dialogue_action=DialogueAction.CONTINUE
        )
        
        success, message = executor.execute_action(state2, action)
        print(f"Result: {message}")
        print(f"New stack: {[str(n) for n in state2.forward_stack]}")
        print(f"t_seen: {state2.t_seen} (unchanged)")
    else:
        print("Cannot backtrack (already at the start)")
    
    # Test 4: ASK
    print("\nTest 4: ASK")
    print("-"*60)
    
    # Only run the dialogue control, not the exploration action
    # Simulates deciding to ASK after some exploration step
    print(f"Dialogue turns: {state2.ask_count}")
    
    # Add a turn (call the state method directly, bypassing the executor)
    state2.add_dialogue_turn(
        question="What did Messi do at this moment?",
        answer="Messi took control of the ball at 5 seconds, showing excellent technique.",
        used_fact_ids=["Lionel Messi|controls|ball@E5"]
    )
    
    print(f"Result: dialogue turn added")
    print(f"Dialogue turns: {state2.ask_count}")
    print(f"Latest turn: {state2.dialogue[-1]}")
    
    # Test 5: budget management
    print("\nTest 5: budget management")
    print("-"*60)
    
    budget = BudgetManager(B_total=60, B_noask=15, max_dialogue_turns=10)
    
    can_continue, reason = budget.check_budget(state2)
    print(f"Can continue: {can_continue}, reason: {reason}")
    
    # Simulate an exhausted budget
    state2.step_count = 65
    can_continue, reason = budget.check_budget(state2)
    print(f"Can continue: {can_continue}, reason: {reason}")

