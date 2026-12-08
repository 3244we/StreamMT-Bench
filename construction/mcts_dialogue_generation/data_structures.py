"""
MCTS dialogue generation - core data structures.

Graph and node representation plus the data-structure mapping (design doc, Ch. 1 and Ch. 11).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Optional, Any
from enum import Enum


class EntityType(Enum):
    """Entity type enum (matches the type codes used in key_triples.json)."""
    PHYSICAL_ENTITY = 1      # physical entity
    ABSTRACT_CONCEPT = 2     # abstract concept
    EVENT_PROCESS = 3        # event / process
    ATTRIBUTE_STATE = 4      # attribute / state
    SPATIOTEMPORAL_UNIT = 5  # spatiotemporal unit
    COLLECTIVE_SYSTEM = 6    # collective / system
    MEDIA_ELEMENT = 7        # media element


@dataclass(frozen=True)
class NodeID:
    """
    Node ID: an (entity, event) instance,
    written as entity@E<event> in the design doc.
    
    frozen=True makes it hashable so it can be used as a dict key / set element.
    """
    entity: str      # canonical entity name (e.g. "Lionel Messi")
    event_id: int    # event index (1-based)
    
    def __str__(self) -> str:
        return f"{self.entity}@E{self.event_id}"
    
    def __repr__(self) -> str:
        return f"NodeID({self.entity}@E{self.event_id})"


@dataclass
class Triple:
    """
    Triple: (subject, relation, object),
    i.e. one fact.
    """
    subject: str           # subject entity (canonical)
    relation: str          # relation
    object: str           # object entity (canonical)
    subject_type: int     # subject type (1-7)
    object_type: int      # object type (1-7)
    level: str            # "global" or "local"
    chunk_id: str         # source chunk
    
    # original surface forms (for display)
    original_subject: str = ""
    original_relation: str = ""
    original_object: str = ""
    
    # unique ID for tracking
    triple_id: Optional[str] = None
    
    def __post_init__(self):
        """Generate a unique ID."""
        if self.triple_id is None:
            # Build the ID from the canonical content
            self.triple_id = f"{self.subject}|{self.relation}|{self.object}"
    
    def to_dict(self) -> dict:
        """Convert to a dict."""
        return {
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "subject_type": self.subject_type,
            "object_type": self.object_type,
            "level": self.level,
            "triple_id": self.triple_id
        }


@dataclass
class Event:
    """
    Event: one time segment of the video.
    """
    event_id: int          # event index (1-based)
    title: str             # event title
    start: float          # start time (s)
    end: float            # end time (s)
    triples: List[Triple] # all triples of this event
    description: str = "" # event description (generated from triples or loaded externally)
    summary: str = ""     # event summary (short version, loaded from JSON)
    importance_score: float = 0.5  # event importance (0-1), computed by the LLM
    
    def __post_init__(self):
        """Post-init: tag each triple with the event it belongs to."""
        for triple in self.triples:
            if triple.triple_id and "@E" not in triple.triple_id:
                # Append the event tag to triple_id
                triple.triple_id = f"{triple.triple_id}@E{self.event_id}"
    
    def get_entities(self) -> Set[str]:
        """Return all entities in this event."""
        entities = set()
        for triple in self.triples:
            entities.add(triple.subject)
            entities.add(triple.object)
        return entities
    
    def get_triples_by_entity(self, entity: str) -> List[Triple]:
        """Return all triples involving the given entity."""
        return [t for t in self.triples 
                if t.subject == entity or t.object == entity]
    
    def generate_description(self, max_tokens: int = 500) -> str:
        """
        Build an event description from the triples.
        Strategy: global-level triples first.
        """
        if self.description:
            return self.description
        
        # Sort by level: global first
        sorted_triples = sorted(self.triples, 
                               key=lambda t: (t.level != "global", t.subject))
        
        # Simple template description (fallback when no external description is loaded).
        # "\u4e8b\u4ef6" is the original (Chinese) word for "Event"; kept as an escape so the
        # generated text stays byte-identical to the version used to build the benchmark.
        lines = [f"\u4e8b\u4ef6 {self.event_id}: {self.title} ({self.start:.1f}s - {self.end:.1f}s)"]
        
        for triple in sorted_triples[:20]:  # cap the number of lines
            lines.append(f"  {triple.subject} {triple.relation} {triple.object}")
        
        self.description = "\n".join(lines)
        return self.description


@dataclass
class CoreEntity:
    """
    Core entity: an important entity that can be the target of a JUMP.
    Corresponds to the entities in key_entities_cross_event.json.
    """
    entity: str              # canonical entity name
    importance_score: float  # importance score (0-1)
    event_count: int        # number of events it appears in
    events: List[int]       # sorted list of events it appears in
    primary_type: int       # primary type
    
    def is_core(self, threshold: float = 0.35) -> bool:
        """Whether this entity counts as a core entity."""
        return self.importance_score >= threshold


@dataclass
class ExplorationState:
    """
    Exploration state: current position in the graph plus history
    (state maintenance, design doc Ch. 3-4).
    """
    # current position
    current_node: NodeID
    current_event: int
    
    # time tag (design doc Ch. 4)
    t_seen: float  # latest time point seen so far (s)
    
    # path stack (design doc Ch. 3)
    forward_stack: List[NodeID] = field(default_factory=list)
    on_stack_set: Set[NodeID] = field(default_factory=set)
    
    # global visit history (prevents cycles; nodes cannot be revisited even after backtracking)
    visited_nodes_ever: Set[NodeID] = field(default_factory=set)
    
    # dialogue state
    dialogue: List[Tuple[str, str]] = field(default_factory=list)  # [(question, answer), ...]
    ask_times: List[float] = field(default_factory=list)  # ask_time of each turn (usually t_seen)
    used_facts: List[List[str]] = field(default_factory=list)  # fact_ids used in each turn
    facts_exposed: Set[str] = field(default_factory=set)  # all facts used so far
    ask_count: int = 0
    
    # budget counters
    step_count: int = 0
    continuous_no_ask: int = 0
    backtrack_count: int = 0
    
    # full exploration trajectory (including backtracks)
    full_trajectory: List[Any] = field(default_factory=list)

    # Result of the most recent backtrack(), so callers can tell whether it really reached the target:
    #   "success"  -> popped, then move_to(target_node) succeeded
    #   "popped"   -> popped only (no target_node / target=None)
    #   "fallback" -> target_node given but already visited / on the stack; popped only, no jump
    #   "failed"   -> already at the root, cannot backtrack
    last_backtrack_status: str = "popped"

    def __post_init__(self):
        """Initialize the stack."""
        if self.current_node not in self.on_stack_set:
            self.forward_stack.append(self.current_node)
            self.on_stack_set.add(self.current_node)
            self.visited_nodes_ever.add(self.current_node)  # record the initial node
    
    def can_move_to(self, node: NodeID) -> bool:
        """Whether we may move to the node (prevents any cycle, including revisits after backtracking)."""
        return node not in self.visited_nodes_ever
    
    def move_to(self, node: NodeID, event_end_time: Optional[float] = None):
        """Move to a new node.

        Args:
            node: target node
            event_end_time: end time (s) of the target event. If given, t_seen is set to
                max(t_seen, event_end_time) to keep time monotonic; if None, t_seen is
                **not** modified (the caller is responsible), so an event_id is never
                mistaken for seconds.
        """
        if not self.can_move_to(node):
            raise ValueError(f"Cannot move to {node}: would create cycle")
        self.current_node = node
        self.current_event = node.event_id
        self.forward_stack.append(node)
        self.on_stack_set.add(node)
        self.visited_nodes_ever.add(node)
        if event_end_time is not None:
            self.t_seen = max(self.t_seen, float(event_end_time))
    
    def backtrack(self, target_node: Optional[NodeID] = None) -> bool:
        """Pop back to the previous node and optionally move on to a new (sibling) node.

        Returns a bool (True = backtrack/jump was executed, False = already at the root)
        for backward compatibility; the fine-grained outcome is stored in
        ``self.last_backtrack_status`` so callers can distinguish "reached target" /
        "popped only" / "failed" instead of silently degrading.
        """
        if len(self.forward_stack) <= 1:
            self.last_backtrack_status = "failed"
            return False  # cannot backtrack past the root

        # pop the current node
        old_node = self.forward_stack.pop()
        self.on_stack_set.remove(old_node)

        # return to the previous node
        self.current_node = self.forward_stack[-1]
        self.current_event = self.current_node.event_id

        self.step_count += 1
        self.backtrack_count += 1

        # If a target node (sibling) is given, move to it
        if target_node:
            if target_node in self.on_stack_set:
                # Target is already on forward_stack: move_to would create a cycle / revisit,
                # so keep only the pop and mark "fallback" so callers know the target was not reached
                self.last_backtrack_status = "fallback"
                return True
            try:
                self.move_to(target_node)
                self.last_backtrack_status = "success"
            except ValueError:
                # target is in visited_nodes_ever (visited before, no longer on the stack): same fallback
                self.last_backtrack_status = "fallback"
            return True

        self.last_backtrack_status = "popped"
        return True
    
    def add_dialogue_turn(self, question: str, answer: str, 
                         used_fact_ids: List[str],
                         ask_time: Optional[float] = None):
        """Append one dialogue turn.

        ask_time: semantic timestamp of this turn's question (usually t_seen).
                 Defaults to self.t_seen for older callers.
        """
        self.dialogue.append((question, answer))
        self.ask_times.append(ask_time if ask_time is not None else self.t_seen)
        self.used_facts.append(used_fact_ids)
        self.facts_exposed.update(used_fact_ids)
        self.ask_count += 1
        self.continuous_no_ask = 0  # reset the consecutive no-ASK counter
    
    def to_dict(self) -> dict:
        """Convert to a dict (for saving)."""
        return {
            "dialogue": self.dialogue,
            "ask_times": self.ask_times,
            "used_facts": self.used_facts,
            "trajectory": {
                "forward_stack": [str(n) for n in self.forward_stack],
                "step_count": self.step_count,
                "backtrack_count": self.backtrack_count
            }
        }


class ActionType(Enum):
    """
    Exploration action type
    
    - MOVE: move to another entity in the current event
    - JUMP: jump to a core entity
    - ADD_ROOT: add a new root node (dynamically grows the search tree)
    """
    MOVE = "MOVE"
    JUMP = "JUMP"
    ADD_ROOT = "ADD_ROOT"
    BACKTRACK = "BACKTRACK"


class DialogueAction(Enum):
    """Dialogue control action."""
    ASK = "ASK"
    CONTINUE = "CONTINUE"
    STOP = "STOP"


@dataclass
class Action:
    """
    Action: an exploration action (no dialogue decision).
    
    Only exploration actions are enumerated during Expansion:
    - MOVE: move to another entity in the current event
    - JUMP: jump to a core entity  
    - ADD_ROOT: add a new root node
    
    Dialogue decisions (ASK/CONTINUE) are made during Simulation by the policy LLM or by rules.
    """
    exploration_action: ActionType
    
    # target node (MOVE/JUMP)
    target_node: Optional[NodeID] = None
    
    # target entity (ADD_ROOT)
    target_entity: Optional[str] = None
    
    # search statistics
    visits: int = 0
    total_reward: float = 0.0
    
    # node-specific dialogue (generated at this node during simulation, not inherited)
    node_dialogue: List[Tuple[str, str]] = field(default_factory=list)
    node_ask_times: List[float] = field(default_factory=list)
    node_used_facts: List[List[str]] = field(default_factory=list)
    
    # flags
    is_terminal: bool = False
    is_fully_expanded: bool = False
    is_root: bool = False
    
    # ASK flag (set during simulation)
    should_ask: bool = False
    
    # generated Q&A, if any (filled in during generation)
    question: Optional[str] = None
    answer: Optional[str] = None
    used_fact_ids: Optional[List[str]] = None
    
    # decision rationale and virtual evaluation
    reasoning: str = ""
    action_score: float = 0.0   # action score given by the model
    virtual_score: float = 0.0  # total score (PredScore)
    
    def __str__(self) -> str:
        if self.exploration_action == ActionType.ADD_ROOT:
            return f"ADD_ROOT({self.target_entity})"
        elif self.target_node:
            return f"{self.exploration_action.value}→{self.target_node}"
        else:
            return f"{self.exploration_action.value}"


if __name__ == "__main__":
    # test code
    node1 = NodeID("Lionel Messi", 5)
    node2 = NodeID("Lionel Messi", 10)
    print(f"Node 1: {node1}")
    print(f"Node 2: {node2}")
    print(f"Are they equal? {node1 == node2}")
    
    # test state
    state = ExplorationState(
        current_node=node1,
        current_event=5,
        t_seen=5
    )
    print(f"\nInitial state: {state.current_node}, t_seen={state.t_seen}")
    
    # test move
    state.move_to(node2)
    print(f"After move: {state.current_node}, t_seen={state.t_seen}")
    print(f"Stack: {[str(n) for n in state.forward_stack]}")
