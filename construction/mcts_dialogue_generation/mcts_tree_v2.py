"""
MCTS dialogue generation (refactored version).

Design overview:
1. Expansion only enumerates exploration actions (MOVE/JUMP; roots are added separately)
2. Dialogue decisions (ASK/CONTINUE) are made by the policy during simulation
3. Simulation runs a rollout, generating Q&A at ASK steps, then judges the dialogue
4. Roots can be added dynamically during search (degree-based selection)
5. Statistics are shared per node; traversal state is kept per path (PathState)
6. Full 8-dimension judge evaluation (4 groups)
7. The UCT exploration constant is configurable (MCTSConfig.c_param)
"""

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple, Optional
from collections import defaultdict

from data_structures import (
    NodeID, ExplorationState, Action, ActionType, DialogueAction
)
from data_loader import VideoEventGraph
from rollout_simulator import RolloutSimulator, RolloutConfig
from mcts_logger import MCTSLogger
from judge_evaluator import JudgeEvaluator
from time_coverage import compute_time_coverage, compute_combined_score


@dataclass
class MCTSConfig:
    """MCTS configuration."""
    c_param: float = 1.0  # UCT exploration constant
    max_iterations: int = 100
    max_depth: int = 50
    num_initial_roots: int = 5  # number of initial roots
    max_roots: int = 10  # maximum number of roots
    # Termination thresholds (used by _is_terminal_state):
    max_step_count: int = 50          # terminate once step_count within a rollout exceeds this
    max_ask_count: int = 10           # terminate once the cumulative ASK count exceeds this
    max_continuous_no_ask: int = 15   # terminate once consecutive non-ASK steps exceed this
    max_asks_per_event: int = 2       # max ASKs at the same event/time point (avoids clustered timestamps)


def _dialogue_hash(dialogue: List[Tuple[str, str]]) -> str:
    dialogue_str = "".join([q + a for q, a in dialogue])
    return hashlib.md5(dialogue_str.encode()).hexdigest()[:8]


@dataclass(eq=False)
class PathState:
    """Path-specific search state sigma from the paper (App. dialogue-search-state).

    A search node is (entity, event); the same node can be reached by several paths.
    Each reaching path stores one PathState on the node. Statistics (visits / total_reward)
    live on the MCTSNode and are shared by all paths, while traversal state, the partial
    dialogue H and the tried transitions are stored per path.

    - state: the ExplorationState of this path when reaching the node (tau_seen, path stack,
        visited nodes); dialogue fields are cleared, H is rebuilt by accumulating node_dialogue along the parent chain.
    - parent: the PathState on the previous node (None for a root path). Following the parent chain yields the path.
    - tried_actions: MOVE/JUMP transitions already tried from this path state.
    - exhausted: this path state has no untried transitions left.
    """
    node: Optional['MCTSNode'] = field(default=None, repr=False)
    state: Optional[ExplorationState] = field(default=None, repr=False)
    parent: Optional['PathState'] = field(default=None, repr=False)
    action: Optional[Action] = None
    context_key: str = ""
    node_dialogue: List[Tuple[str, str]] = field(default_factory=list)
    node_ask_times: List[float] = field(default_factory=list)
    node_used_facts: List[List[str]] = field(default_factory=list)
    tried_actions: List[Action] = field(default_factory=list)
    exhausted: bool = False

    def chain(self) -> List['PathState']:
        """List of PathStates from the root to this path state."""
        out: List['PathState'] = []
        cur: Optional['PathState'] = self
        while cur is not None:
            out.append(cur)
            cur = cur.parent
        out.reverse()
        return out


@dataclass
class MCTSNode:
    """
    MCTS tree node.

    dialogue_action is not stored, because expansion does not decide dialogue actions.
    Node identity is (entity, event); `state` is only the state of the first reaching path (for display);
    path-specific state lives in path_states.
    """
    state: ExplorationState
    parents: List['MCTSNode'] = field(default_factory=list)  # multiple parents supported (DAG)
    path_states: List[PathState] = field(default_factory=list, compare=False, repr=False)
    action: Optional[Action] = None  # action that led to this node
    
    # UCT statistics
    visits: int = 0
    total_reward: float = 0.0
    
    # Node-specific dialogue (generated at this node during simulation, excluding what is inherited from the path)
    node_dialogue: List[Tuple[str, str]] = field(default_factory=list)
    node_ask_times: List[float] = field(default_factory=list)
    node_used_facts: List[List[str]] = field(default_factory=list)
    
    # Children
    children: List['MCTSNode'] = field(default_factory=list)
    
    # Expansion
    # tried_actions: actions already tried at this node (used by _expand to filter candidates)
    tried_actions: List[Action] = field(default_factory=list)
    is_fully_expanded: bool = False
    is_terminal: bool = False
    
    # Extra info
    is_root: bool = False  # whether this is a root node
    depth: int = 0
    
    def __post_init__(self):
        """Post-init hook.

        Note: terminal-state checks are handled by ``MCTS._is_terminal_state`` (reading the
        configurable thresholds in ``MCTSConfig``); ``is_terminal`` is not set here from a
        hard-coded value, to stay consistent with the config. The ``is_terminal`` field may still be
        written externally (e.g., checkpoint deserialization or explicit checks in _expand).
        """
        return None

    def get_uct_value(self, c: float, parent_visits: Optional[int] = None) -> float:
        """Compute the UCT value."""
        if self.visits == 0:
            return float('inf')
        
        if parent_visits is None:
            return self.total_reward / self.visits
        
        exploitation = self.total_reward / self.visits
        # Add a tiny epsilon to avoid log(0)
        pv = max(1, parent_visits)
        exploration = c * (math.log(pv) / self.visits) ** 0.5
        return exploitation + exploration
    
    def update(self, reward: float, is_root_path: bool = False):
        """
        Update statistics.
        
        Args:
            reward: reward value
            is_root_path: (deprecated) unused under the accumulated-dialogue design
        """
        self.visits += 1
        
        # Under the accumulated-dialogue design all nodes are treated equally, because:
        # 1. the reward reflects the quality of the full root-to-leaf path
        # 2. every node contributes dialogue via node_dialogue
        # 3. deeper nodes contribute more turns and should not be penalized
        self.total_reward += reward
        
        # # Old depth-decay logic (deprecated)
        # if self.is_root:
        #     self.total_reward += reward
        # else:
        #     decay = 0.95
        #     decayed_reward = reward * (decay ** self.depth)
        #     self.total_reward += decayed_reward
    
    def add_child(self, next_state: ExplorationState, action: Action) -> 'MCTSNode':
        """Add a child node."""
        child = MCTSNode(
            state=next_state,
            parents=[self],  # parents list
            action=action,
            is_root=False,
            depth=self.depth + 1
        )
        self.children.append(child)
        return child
    
    def most_visited_child(self) -> Optional['MCTSNode']:
        """Return the most visited child."""
        if not self.children:
            return None
        return max(self.children, key=lambda c: c.visits)
    
    def best_child(self, c: float = 1.414) -> Optional['MCTSNode']:
        """Return the child with the highest UCT value."""
        if not self.children:
            return None
        # Pass this node's visit count as parent_visits
        return max(self.children, key=lambda child: child.get_uct_value(c, self.visits))


class MCTS:
    """
    Monte Carlo tree search (refactored).
    
    Key features:
    1. Multiple roots, with dynamic root addition
    2. Expansion only enumerates exploration actions
    3. Simulation runs a rollout and generates Q&A
    4. Path-specific state per node (PathState)
    """

    REWARD_VERSION = "weighted_time_coverage_v1"
    # Checkpoint format identifiers (a checkpoint written with another format is rejected).
    SEARCH_VERSION = "entity_event_pathstate_v1"
    
    def __init__(
        self,
        graph: VideoEventGraph,
        rollout_simulator: RolloutSimulator,
        config: Optional[MCTSConfig] = None,
        random_seed: int = 42,
        logger: Optional[MCTSLogger] = None,
        judge_evaluator: Optional[JudgeEvaluator] = None,
        video_summary: Optional[str] = None
    ):
        self.graph = graph
        self.rollout_simulator = rollout_simulator
        self.config = config or MCTSConfig()
        self.logger = logger  # optional logger
        self.judge_evaluator = judge_evaluator
        # Make sure video_summary always has a value (possibly an empty string)
        self.video_summary = video_summary if video_summary is not None else ""
        
        # Global statistics (fed back to the LLM to guide exploration)
        self.global_node_visits = defaultdict(int) 
        
        # Set the random seed (for reproducibility)
        import random
        random.seed(random_seed)
        print(f"[MCTS] Random seed set to {random_seed}")
        # Logger initialization happens after initialize_roots
        
        # Root management
        self.roots: List[MCTSNode] = []
        # Note: roots are de-duplicated by (entity, event) in _dynamic_add_root via self.roots;
        # no separate root-entity set is kept.
        self.available_core_entities: List[Tuple[str, float]] = []  # (entity, importance)
        self.leaves: List[MCTSNode] = []  # all frontier (leaf) nodes (candidate set)
        
        # Statistics
        self.total_simulations = 0
        self.cache_hits = 0
        self.global_node_visits = defaultdict(int)  # str(node_id) -> count
        self.global_edge_visits = defaultdict(lambda: defaultdict(int))  # str(node_A) -> {str(node_B) -> count}
        
        # Results
        self.best_reward = -1.0
        self.best_trajectory = []
        
        # Caches and registries
        self.rollout_cache: Dict[str, Dict] = {}   # deprecated
        self.policy_cache: Dict[str, Dict] = {}    # node_key → {candidate_actions, should_ask}
        self.state_qa_registry: Dict[str, Tuple[str, str, List[str]]] = {}  # global QA registry (state_key -> QA)
        self.planning_registry: Dict[str, Dict] = {}  # planning cache (plan_key -> plan_result)
        
        # Node registry (for cross-tree connections)
        self.node_registry: Dict[str, MCTSNode] = {}
        
        # Checkpoint resume
        self.checkpoint_file: Optional[str] = None

        # Total video duration (seconds), used by the logger for time-coverage scoring.
        # Max end time over all events; None if the graph has no events, in which case
        # the logger falls back to uniformity only (the main loop is unaffected).
        try:
            if self.graph.events:
                self.video_duration: Optional[float] = float(
                    max(ev.end for ev in self.graph.events.values())
                )
            else:
                self.video_duration = None
        except Exception:
            self.video_duration = None

        # Inject video_duration into the logger (if present and not yet set) so that
        # log_simulation_result / save_final_results can use it directly.
        if self.logger is not None and getattr(self.logger, "video_duration", None) is None:
            self.logger.video_duration = self.video_duration
            if self.video_duration is not None:
                print(
                    f"[MCTS] Injected video_duration={self.video_duration:.2f}s "
                    f"into logger (for time-coverage scoring)",
                    flush=True,
                )

        # Consistency guard: MCTSConfig.max_ask_count and RolloutConfig.max_dialogue_turns
        # are two independent settings (the former drives _is_terminal_state / early stop, the
        # latter is the hard cap inside the rollout). Both are aligned to the smaller value
        # to avoid inconsistent behavior downstream.
        try:
            ro_cfg = self.rollout_simulator.config
            ro_max = int(getattr(ro_cfg, "max_dialogue_turns", self.config.max_ask_count))
            mc_max = int(self.config.max_ask_count)
            if ro_max != mc_max:
                aligned = min(ro_max, mc_max)
                print(
                    f"[MCTS] WARNING: MCTSConfig.max_ask_count={mc_max} and "
                    f"RolloutConfig.max_dialogue_turns={ro_max} differ; "
                    f"aligning both to {aligned} (the smaller value)",
                    flush=True,
                )
                self.config.max_ask_count = aligned
                ro_cfg.max_dialogue_turns = aligned
        except Exception as _align_err:
            print(f"[MCTS] failed to align dialogue-turn limits: {_align_err}", flush=True)

    # Note: save_checkpoint / load_checkpoint are implemented below and store the full
    # DAG tree structure, global_edge_visits and available_root_candidates.

    # ------------------------------------------------------------------
    # PathState helpers
    # ------------------------------------------------------------------
    def _attach_root_path_state(self, node: MCTSNode, state: ExplorationState) -> PathState:
        """Add a root path state (parent=None) to a node."""
        ps = PathState(node=node, state=state, parent=None, action=None,
                       context_key=_dialogue_hash([]))
        node.path_states.append(ps)
        self._refresh_frontier(node)
        return ps

    @staticmethod
    def _node_has_open_path_state(node: MCTSNode) -> bool:
        return any(not ps.exhausted for ps in node.path_states)

    def _refresh_frontier(self, node: MCTSNode) -> None:
        """A node is in the frontier iff it is not terminal and has at least one non-exhausted path state."""
        is_open = (not node.is_terminal) and self._node_has_open_path_state(node)
        node.is_fully_expanded = not is_open
        if is_open:
            if node not in self.leaves:
                self.leaves.append(node)
        elif node in self.leaves:
            self.leaves.remove(node)

    def _dynamic_add_root(self, iteration: int):
        """
        Dynamically add a root node.

        Strategy: among the remaining candidates, pick the (entity, event) node with the highest
        degree (number of associated triples). Candidates are explicitly sorted by degree, and
        candidates that fail to be added are discarded so the search does not get stuck on them.
        """
        # Check whether any candidates remain
        if not hasattr(self, 'available_root_candidates') or not self.available_root_candidates:
            return

        while self.available_root_candidates:
            # Highest degree; ties keep the original list order (max returns the first maximum)
            selected_candidate, degree = max(
                self.available_root_candidates, key=lambda item: item[1]
            )
            entity_name, event_id = selected_candidate
            self.available_root_candidates = [
                (cand, weight) for cand, weight in self.available_root_candidates
                if cand != selected_candidate
            ]
            if self._add_new_root_at_event(entity_name, event_id):
                print(f"\n  === [Dynamic Init] Added NEW ROOT: {entity_name}@E{event_id} (degree={degree}) ===", flush=True)
                return
    def initialize_roots(self, num_roots: int = 5):
        """
        Initialize root nodes.
        
        Strategy: weighted random sampling of (entity, event) nodes by in/out degree.
        """
        # 1. Build the candidate pool of all (entity, event) nodes and compute their degrees
        print(f"Building candidate pool from core entities...")
        
        candidates_with_degree = []  # [(entity, event_id), degree]
        used_nodes = set()
        
        for entity_name, core_entity in self.graph.core_entities.items():
            for event_id in core_entity.events:
                # Degree of this node (number of triples in this event involving the entity)
                event = self.graph.events[event_id]
                degree = sum(
                    1 for triple in event.triples
                    if entity_name in [triple.subject, triple.object]
                )
                
                if degree > 0:  # keep only connected nodes
                    candidates_with_degree.append(((entity_name, event_id), degree))
        
        print(f"  Total candidate nodes: {len(candidates_with_degree)}")
        
        # 2. Initialize roots by weighted random sampling
        import random
        root_info = []
        
        for i in range(num_roots):
            if not candidates_with_degree:
                break
            
            # Weighted random sampling
            candidates, weights = zip(*candidates_with_degree)
            selected = random.choices(candidates, weights=weights, k=1)[0]
            entity_name, start_event_id = selected
            
            # Create the root node
            start_event = self.graph.events[start_event_id]
            initial_state = ExplorationState(
                current_node=NodeID(entity_name, start_event_id),
                current_event=start_event_id,
                t_seen=start_event.end  # end timestamp of this event (seconds)
            )
            
            root_node = MCTSNode(
                state=initial_state,
                parents=[],
                action=None,
                is_root=True,
                depth=0
            )
            self._attach_root_path_state(root_node, initial_state)

            self.roots.append(root_node)
            if root_node not in self.leaves:
                self.leaves.append(root_node)  # add to the global leaf set
            used_nodes.add((entity_name, start_event_id))
            
            # Register the node
            node_key = self._get_node_key(initial_state)
            self.node_registry[node_key] = root_node
            self.global_node_visits[str(initial_state.current_node)] += 1
            
            # Look up the corresponding degree
            degree = next(d for c, d in candidates_with_degree if c == selected)
            
            print(f"  Root {i+1}: {entity_name}@E{start_event_id} (degree={degree})")
            
            root_info.append({
                'entity': entity_name,
                'event_id': start_event_id,
                'degree': degree
            })
            
            # Remove from the candidate pool
            candidates_with_degree = [
                (c, d) for c, d in candidates_with_degree if c != selected
            ]
        
        if self.logger:
            self.logger.log_initialization(
                config={
                    'max_iterations': self.config.max_iterations,
                    'c_param': self.config.c_param,
                    'max_depth': self.config.max_depth,
                    'num_initial_roots': self.config.num_initial_roots
                },
                roots_info=root_info
            )
        
        # 3. Keep the remaining candidate pool for later dynamic addition
        self.available_root_candidates = candidates_with_degree
        
        print(f"✓ {len(self.roots)} roots initialized")
        print(f"✓ {len(self.available_root_candidates)} candidate nodes available for dynamic expansion\n")
    
    def _serialize_node(self, node: 'MCTSNode', visited: set) -> dict:
        """Recursively serialize a node and its subtree."""
        node_id = id(node)
        if node_id in visited:
            return {'ref': node_id}  # avoid circular references
        
        visited.add(node_id)
        
        return {
            'id': node_id,
            'state': node.state,
            'visits': node.visits,
            'total_reward': node.total_reward,
            'node_dialogue': node.node_dialogue,
            'node_ask_times': node.node_ask_times,
            'node_used_facts': node.node_used_facts,
            'action': node.action,
            'is_fully_expanded': node.is_fully_expanded,
            'is_terminal': node.is_terminal,
            'is_root': node.is_root,
            'depth': node.depth,
            'tried_actions': node.tried_actions,
            'path_states': [
                {
                    'id': id(ps),
                    'parent': id(ps.parent) if ps.parent is not None else None,
                    'state': ps.state,
                    'action': ps.action,
                    'context_key': ps.context_key,
                    'node_dialogue': ps.node_dialogue,
                    'node_ask_times': ps.node_ask_times,
                    'node_used_facts': ps.node_used_facts,
                    'tried_actions': ps.tried_actions,
                    'exhausted': ps.exhausted,
                }
                for ps in node.path_states
            ],
            'children': [self._serialize_node(child, visited) for child in node.children]
        }
    
    def save_checkpoint(self, iteration: int, checkpoint_file: str):
        """
        Save the MCTS tree state to a checkpoint file.
        
        Args:
            iteration: current iteration
            checkpoint_file: checkpoint file path
        """
        import pickle
        from pathlib import Path
        
        # Make sure the directory exists
        Path(checkpoint_file).parent.mkdir(parents=True, exist_ok=True)
        
        # Serialize the full tree structure
        visited = set()
        
        # Convert nested defaultdict to plain dict
        global_edge_visits_dict = {}
        for k, v in self.global_edge_visits.items():
            global_edge_visits_dict[k] = dict(v)
        
        checkpoint_data = {
            'reward_version': self.REWARD_VERSION,
            'search_version': self.SEARCH_VERSION,
            'iteration': iteration,
            'total_simulations': self.total_simulations,
            'cache_hits': self.cache_hits,
            'state_qa_registry': self.state_qa_registry,
            'policy_cache': self.policy_cache,
            'planning_registry': self.planning_registry,
            'global_node_visits': dict(self.global_node_visits),
            'global_edge_visits': global_edge_visits_dict,
            'best_reward': self.best_reward,
            'best_trajectory': self.best_trajectory,
            'roots_trees': [self._serialize_node(root, visited) for root in self.roots],
            'available_root_candidates': getattr(self, 'available_root_candidates', []),
        }
        
        with open(checkpoint_file, 'wb') as f:
            pickle.dump(checkpoint_data, f)
        
        print(f"💾 Checkpoint saved at iteration {iteration}: {checkpoint_file}")
    
    def _deserialize_node(self, node_data: dict, node_map: dict) -> 'MCTSNode':
        """Recursively deserialize a node and its subtree."""
        # Check whether this is a reference
        if 'ref' in node_data:
            return node_map[node_data['ref']]
        
        node_id = node_data['id']
        
        # Create the node
        node = MCTSNode(
            state=node_data['state'],
            parents=[],
            action=node_data.get('action'),
            is_root=node_data.get('is_root', False),
            depth=node_data.get('depth', 0)
        )
        
        # Restore attributes
        node.visits = node_data['visits']
        node.total_reward = node_data['total_reward']
        node.node_dialogue = node_data.get('node_dialogue', [])
        node.node_ask_times = node_data.get('node_ask_times', [])
        node.node_used_facts = node_data.get('node_used_facts', [])
        node.is_fully_expanded = node_data.get('is_fully_expanded', False)
        node.is_terminal = node_data.get('is_terminal', False)
        node.tried_actions = node_data.get('tried_actions', [])
        # Path states are linked after all nodes are restored (a parent may belong to a node not yet restored)
        node._pending_path_states = node_data.get('path_states', [])
        
        # Add the node to the map first (handles circular references)
        node_map[node_id] = node
        
        # Recursively restore children
        node.children = [
            self._deserialize_node(child_data, node_map)
            for child_data in node_data.get('children', [])
        ]
        
        # Set the children's parent references
        for child in node.children:
            if node not in child.parents:
                child.parents.append(node)
        
        return node
    
    def load_checkpoint(self, checkpoint_file: str) -> int:
        """
        Restore the MCTS tree state from a checkpoint file.
        
        Args:
            checkpoint_file: checkpoint file path
            
        Returns:
            Number of completed iterations
        """
        import pickle
        
        with open(checkpoint_file, 'rb') as f:
            checkpoint_data = pickle.load(f)

        reward_version = checkpoint_data.get('reward_version')
        if reward_version != self.REWARD_VERSION:
            raise ValueError(
                "Incompatible checkpoint reward version: "
                f"{reward_version!r} != {self.REWARD_VERSION!r}. "
                "Start a fresh MCTS search."
            )
        search_version = checkpoint_data.get('search_version')
        if search_version != self.SEARCH_VERSION:
            raise ValueError(
                "Incompatible checkpoint search version: "
                f"{search_version!r} != {self.SEARCH_VERSION!r}. "
                "Start a fresh MCTS search."
            )
        
        # Restore statistics
        self.total_simulations = checkpoint_data['total_simulations']
        self.cache_hits = checkpoint_data['cache_hits']
        self.global_node_visits = defaultdict(int, checkpoint_data['global_node_visits'])
        
        # Restore global_edge_visits
        self.global_edge_visits = defaultdict(lambda: defaultdict(int))
        for k, v in checkpoint_data.get('global_edge_visits', {}).items():
            self.global_edge_visits[k] = defaultdict(int, v)
        
        # Restore best results
        self.best_reward = checkpoint_data.get('best_reward', -1.0)
        self.best_trajectory = checkpoint_data.get('best_trajectory', [])
        
        # Restore caches
        self.state_qa_registry = checkpoint_data['state_qa_registry']
        self.policy_cache = checkpoint_data['policy_cache']
        self.planning_registry = checkpoint_data['planning_registry']
        
        # Restore the root-candidate list
        self.available_root_candidates = checkpoint_data.get('available_root_candidates', [])

        # Restore the full tree structure
        node_map = {}
        self.roots = []
        self.leaves = []
        self.node_registry = {}

        if 'roots_trees' in checkpoint_data:
            for root_tree_data in checkpoint_data['roots_trees']:
                root_node = self._deserialize_node(root_tree_data, node_map)
                self.roots.append(root_node)

            # Link path states, then rebuild node_registry and leaves
            ps_map: Dict[int, PathState] = {}
            pending_links: List[Tuple[PathState, Optional[int]]] = []
            for node in node_map.values():
                node.path_states = []
                for ps_data in getattr(node, '_pending_path_states', []) or []:
                    ps = PathState(
                        node=node,
                        state=ps_data['state'],
                        parent=None,
                        action=ps_data.get('action'),
                        context_key=ps_data.get('context_key', ''),
                        node_dialogue=ps_data.get('node_dialogue', []),
                        node_ask_times=ps_data.get('node_ask_times', []),
                        node_used_facts=ps_data.get('node_used_facts', []),
                        tried_actions=ps_data.get('tried_actions', []),
                        exhausted=ps_data.get('exhausted', False),
                    )
                    node.path_states.append(ps)
                    ps_map[ps_data['id']] = ps
                    pending_links.append((ps, ps_data.get('parent')))
                if hasattr(node, '_pending_path_states'):
                    del node._pending_path_states
            for ps, parent_id in pending_links:
                ps.parent = ps_map.get(parent_id) if parent_id is not None else None
            visited_nodes: Set[int] = set()
            for root_node in self.roots:
                self._rebuild_registry_and_leaves(root_node, visited_nodes)
        else:
            raise ValueError('Checkpoint does not contain a search tree (roots_trees).')

        iteration = checkpoint_data['iteration']
        print(f"✅ Checkpoint loaded: resumed from iteration {iteration}")
        print(f"   - Total simulations: {self.total_simulations}")
        print(f"   - Cache hits: {self.cache_hits}")
        print(f"   - QA cache size: {len(self.state_qa_registry)}")
        print(f"   - Policy cache size: {len(self.policy_cache)}")
        print(f"   - Roots: {len(self.roots)}")
        print(f"   - Total nodes: {len(node_map)}")
        print(f"   - Leaves: {len(self.leaves)}")
        
        return iteration
    
    def _rebuild_registry_and_leaves(self, node: 'MCTSNode', visited: Optional[Set[int]] = None):
        """Rebuild node_registry and leaves; supports DAGs and avoids repeated recursion."""
        if visited is None:
            visited = set()
        node_id = id(node)
        if node_id in visited:
            return
        visited.add(node_id)

        # Register the node
        node_key = self._get_node_key(node.state)
        self.node_registry[node_key] = node
        
        # frontier: not terminal and has at least one non-exhausted path state
        self._refresh_frontier(node)
        
        # Recurse into children
        for child in node.children:
            self._rebuild_registry_and_leaves(child, visited)
    
    def search(self, num_iterations: Optional[int] = None, checkpoint_callback=None, checkpoint_interval: int = 0, start_iteration: int = 0) -> List[MCTSNode]:
        """
        Run MCTS search.
        
        Args:
            num_iterations: number of iterations
            checkpoint_callback: checkpoint callback, called as callback(iteration, mcts) after each iteration
            checkpoint_interval: save a checkpoint every N iterations (0 disables saving)
            start_iteration: starting iteration (for resuming)
        
        Returns:
            List of root nodes
        """
        iterations = num_iterations or self.config.max_iterations
        
        # Timing
        import time
        total_start_time = time.time()
        print(f"⏱️  Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        
        # Resume from checkpoint
        if start_iteration > 0:
            print(f"🔄 Resuming from iteration {start_iteration}", flush=True)
        
        print(f"Starting MCTS search: {iterations} iterations (from {start_iteration})", flush=True)
        print(f"UCT parameter c = {self.config.c_param}", flush=True)
        if checkpoint_interval > 0:
            print(f"💾 Checkpoint interval: every {checkpoint_interval} iterations", flush=True)
        print("="*60, flush=True)
        
        for iteration in range(start_iteration, iterations):
            # Print iteration start for visibility
            iter_start = time.time()
            # Snapshot the cumulative cache-hit count and take the delta at the end; the
            # counter is monotonic, so `self.cache_hits > 0` cannot tell whether this
            # iteration hit the cache.
            iter_cache_hits_start = self.cache_hits
            print(f"\n[Iteration {iteration+1}/{iterations}] ⏱️  {time.strftime('%H:%M:%S')}", flush=True)
            
            # 0. Dynamic root initialization: add a new root every 10 iterations
            #    (not at iteration 0; the initial number of roots is num_initial_roots)
            if iteration > 0 and iteration % 10 == 0:
                self._dynamic_add_root(iteration)

            # 1. Global selection: pick a node from the frontier, then sample one of its recorded path states uniformly at random
            node, selection_path, path_state = self._select()
            root = selection_path[0]  # the first node of the path is the root

            # Record the visit
            self.global_node_visits[str(node.state.current_node)] += 1

            print(f"  ⏱️  Selection: {time.time()-iter_start:.2f}s", flush=True)
            t_exp = time.time()
            # 2. Expansion: expand one untried MOVE/JUMP from the selected path state
            if not node.is_terminal and not path_state.exhausted:
                child, child_path_state = self._expand(node, path_state)
                # If expansion succeeds, the path extends to the child
                if child_path_state is not path_state:
                    node = child
                    path_state = child_path_state
                    selection_path.append(node)
                    self.global_node_visits[str(node.state.current_node)] += 1

            print(f"  ⏱️  Expansion: {time.time()-t_exp:.2f}s", flush=True)
            t_sim = time.time()
            # 3. Simulation: run a rollout from the (expanded) path state and evaluate it
            reward = self._simulate(node, selection_path, iteration, path_state=path_state)
            
            print(f"  ⏱️  Simulation: {time.time()-t_sim:.2f}s", flush=True)
            # Timeline (note: _back_start = end of simulation = start of backprop):
            #   iter_start → [Select] → t_exp → [Expand] → t_sim → [Simulate] → t_back_start
            #   → [Backprop] → t_back_end
            # Monotonic names keep the phases separate so the timing breakdown stays
            # accurate.
            t_back_start = time.time()
            # 4. Backpropagation: propagate the reward along the actual search path
            is_root_path = (len(root.parents) == 0)  # a root has no parents
            self._backpropagate_path(selection_path, reward, is_root_path)
            t_back_end = time.time()

            # --- Timing and ETA ---
            iter_duration = t_back_end - iter_start
            d_sel = t_exp - iter_start
            d_exp = t_sim - t_exp
            d_sim = t_back_start - t_sim
            d_back = t_back_end - t_back_start

            # Simulation-internal timing breakdown (written by _simulate into self.last_sim_times).
            # The keys must match those written by _simulate:
            # 'rollout_pure' / 'qa_generation' / 'planning' / 'judge'.
            sim_details = getattr(self, 'last_sim_times', {})
            
            # Compute ETA
            elapsed_total = time.time() - total_start_time
            avg_time = elapsed_total / (iteration + 1)
            remaining_iters = iterations - (iteration + 1)
            eta_seconds = avg_time * remaining_iters
            
            # Format ETA
            eta_str = f"{int(eta_seconds // 3600)}h {int((eta_seconds % 3600) // 60)}m {int(eta_seconds % 60)}s"
            
            print(f"\n[Time Report Iter {iteration+1}]", flush=True)
            print(f"  ├─ Select  : {d_sel:.2f}s", flush=True)
            print(f"  ├─ Expand  : {d_exp:.2f}s", flush=True)
            print(f"  ├─ Simulate: {d_sim:.2f}s", flush=True)
            if sim_details:
                # Keys match those written to _simulate.last_sim_times
                print(f"  │   ├─ Rollout : {sim_details.get('rollout_pure', 0):.2f}s", flush=True)
                print(f"  │   ├─ Plan    : {sim_details.get('planning', 0):.2f}s", flush=True)
                print(f"  │   ├─ QA      : {sim_details.get('qa_generation', 0):.2f}s", flush=True)
                print(f"  │   └─ Judge   : {sim_details.get('judge', 0):.2f}s", flush=True)
            print(f"  ├─ Backprop: {d_back:.2f}s", flush=True)
            print(f"  └─ TOTAL   : {iter_duration:.2f}s | Avg: {avg_time:.2f}s | ETA: {eta_str}", flush=True)
            print(f"  📊 Total elapsed: {int(elapsed_total//3600)}h {int((elapsed_total%3600)//60)}m {int(elapsed_total%60)}s\n", flush=True)
            print("="*60, flush=True)
            self.total_simulations += 1
            
            
            # Log iteration info
            if self.logger:
                # Get action type from the node's action
                action_type = node.action.exploration_action.name if node.action else "ROOT"
                
                # Collect stats
                stats = {
                    'total_simulations': self.total_simulations,
                    'cache_hits': self.cache_hits,
                    'num_roots': len(self.roots),
                    'is_root_path': is_root_path,
                    # The reward field is already the weighted/backprop reward; the components are
                    # kept as well to compare the raw judge score with the time-coverage effect.
                    'judge_reward': getattr(self, 'last_judge_reward', None),
                    'time_coverage_score': (
                        getattr(self, 'last_time_coverage', {}) or {}
                    ).get('score'),
                    'backprop_reward': reward,
                }
                
                self.logger.log_iteration(
                    iteration=iteration,
                    selected_root=f"{root.state.current_node.entity}@E{root.state.current_event}",
                    selected_node=f"{node.state.current_node.entity}@E{node.state.current_event}",
                    action_type=action_type,
                    reward=reward,
                    cache_hit=(self.cache_hits > iter_cache_hits_start),
                    stats=stats
                )
            
            # Save checkpoint
            if checkpoint_interval > 0 and (iteration + 1) % checkpoint_interval == 0:
                if self.checkpoint_file:
                    self.save_checkpoint(iteration + 1, self.checkpoint_file)
            
            # Invoke callback
            if checkpoint_callback:
                checkpoint_callback(iteration + 1, self)
        
        print("\n" + "="*60)
        print("MCTS search completed!")
        self._print_final_stats()
        
        # Save final results (only complete best dialogues; ties are kept)
        if self.logger:
            final_stats = {
                'total_simulations': self.total_simulations,
                'cache_hits': self.cache_hits,
                'cache_hit_rate': self.cache_hits / max(1, self.total_simulations),
                'qa_cache_size': len(self.state_qa_registry),
                'policy_cache_size': len(self.policy_cache)
            }

            # Final selection (as in the paper):
            #   among all candidate dialogues that pass the validity checks, keep those tied for the highest J,
            #   J = 0.7*J_qual + 0.3*J_time, i.e., the reward actually backpropagated during this search
            #   (backprop_reward in the simulation file, based on runtime ask_times).
            #   No separate list ranked by J_qual alone is kept.
            best_combined = 0.0
            selected_dialogues: List[Dict] = []

            if self.logger.iteration_logs:
                eps = 1e-9
                records: List[Dict] = []
                for log in self.logger.iteration_logs:
                    iteration_id = log.get('iteration')
                    if iteration_id is None:
                        continue
                    sim_file = f"{self.logger.log_dir}/simulation_{iteration_id:04d}.json"
                    try:
                        with open(sim_file, 'r', encoding='utf-8') as f:
                            sim_data = json.load(f)
                    except Exception:
                        continue
                    if not sim_data.get('judge_valid'):
                        continue
                    if not sim_data.get('dialogue'):
                        continue
                    try:
                        j_value = float(sim_data.get('backprop_reward'))
                    except (TypeError, ValueError):
                        continue
                    records.append({
                        'iteration': log['iteration'],
                        'reward': j_value,
                        'backprop_reward': j_value,
                        'combined_score': j_value,
                        'judge_reward': sim_data.get('judge_reward'),
                        'judge_valid': True,
                        'time_coverage': sim_data.get('time_coverage'),
                        'dialogue': sim_data.get('dialogue', []),
                    })

                if records:
                    best_combined = max(r['combined_score'] for r in records)
                    selected_dialogues = [
                        r for r in records
                        if abs(r['combined_score'] - best_combined) <= eps
                    ]

            print(f"\n  Best J (valid dialogues): {best_combined:.4f} "
                  f"(ties: {len(selected_dialogues)})")

            self.logger.save_final_results(
                best_reward=best_combined,
                best_dialogues=selected_dialogues,
                final_stats=final_stats,
                best_dialogues_by_combined=selected_dialogues,
                best_combined_score=best_combined,
            )
            self.logger.generate_summary_report()
        
        return self.roots
    
    def _select(self) -> Tuple[MCTSNode, List[MCTSNode], PathState]:
        """
        Global selection (as in the paper, App. dialogue-search-initialization):
        1. If the frontier (leaves) has unvisited nodes, pick one uniformly at random; otherwise pick the highest UCB;
        2. Sample one of the selected node's (non-exhausted) path states uniformly at random;
              this iteration's expansion / simulation / backpropagation all use that path.
        
        Returns:
            (best_node, path, path_state): the selected node, the path from the root to the node (list of nodes),
            and the selected path state
        """
        candidates = self.leaves  # already a list
        if not candidates:
            # Fallback: if leaves is empty (should not happen), use the first root
            if self.roots:
                root_ps = self.roots[0].path_states[0]
                return self.roots[0], [self.roots[0]], root_ps
            else:
                raise ValueError("No leaves and no roots available for selection")
        
        print(f"\n  === Global Selection (Frontier: {len(candidates)} nodes) ===", flush=True)
        
        # Step 1: choose the best leaf node
        # Prefer unvisited nodes (visits=0); random.choice avoids the FIFO order of the
        # leaves list starving deep children / new roots.
        import random as _rng
        unvisited = [n for n in candidates if n.visits == 0]
        
        if unvisited:
            best_leaf = _rng.choice(unvisited)
            print(f"  ✓ Selected unvisited node (exploration priority)", flush=True)
            print(f"    Node: {best_leaf.state.current_node.entity}@E{best_leaf.state.current_event}", flush=True)
            print(f"    Reason: Random pick among {len(unvisited)} unvisited candidates", flush=True)
            
            # Show other unvisited nodes (sample at most 5)
            if len(unvisited) > 1:
                others = [n for n in unvisited if n is not best_leaf][:5]
                if others:
                    print(f"    Other unvisited nodes ({len(unvisited)-1} more, showing up to 5):", flush=True)
                    for other in others:
                        print(f"      - {other.state.current_node.entity}@E{other.state.current_event}", flush=True)
        else:
            # Pick the highest-UCB node among all visited nodes
            # Compute the UCT of all candidates and sort
            candidates_with_uct = []
            for leaf in candidates:
                uct = self._get_leaf_max_uct(leaf)
                candidates_with_uct.append((leaf, uct))
            
            # Sort by UCT, descending
            candidates_with_uct.sort(key=lambda x: x[1], reverse=True)
            best_leaf, best_uct = candidates_with_uct[0]
            
            print(f"  ✓ Selected best UCT node (exploitation)", flush=True)
            print(f"    Node: {best_leaf.state.current_node.entity}@E{best_leaf.state.current_event}", flush=True)
            print(f"    UCT: {best_uct:.4f}, Visits: {best_leaf.visits}, AvgReward: {best_leaf.total_reward/max(1,best_leaf.visits):.4f}", flush=True)
            print(f"    Total Reward: {best_leaf.total_reward:.4f}, Depth: {best_leaf.depth}", flush=True)
            
            # Show where this node came from (parent info)
            if best_leaf.parents:
                print(f"    Parents ({len(best_leaf.parents)}): {', '.join([f'{p.state.current_node.entity}@E{p.state.current_event}(V:{p.visits})' for p in best_leaf.parents[:3]])}", flush=True)
            
            # Show the top-10 candidates for comparison
            print(f"    Top {min(10, len(candidates_with_uct))} candidates (sorted by UCT):", flush=True)
            for i, (node, uct) in enumerate(candidates_with_uct[:10], start=1):
                marker = "★" if node == best_leaf else " "
                avg_reward = node.total_reward / max(1, node.visits)
                num_parents = len(node.parents)
                parent_info = f"P:{num_parents}" if num_parents > 0 else "ROOT"
                print(f"      {marker}#{i}: {node.state.current_node.entity}@E{node.state.current_event} "
                      f"UCT:{uct:.4f} V:{node.visits} R:{avg_reward:.4f} D:{node.depth} {parent_info}", flush=True)
        
        # Step 2: sample uniformly among the node's recorded path states (non-exhausted only)
        open_states = [ps for ps in best_leaf.path_states if not ps.exhausted]
        pool = open_states or best_leaf.path_states
        path_state = _rng.choice(pool)
        path = [ps.node for ps in path_state.chain()]
        if len(best_leaf.path_states) > 1:
            print(
                f"    Path state: sampled 1 of {len(pool)} open path states "
                f"({len(best_leaf.path_states)} recorded at this node)",
                flush=True,
            )
        print(
            f"    Path ({len(path)} nodes): "
            + " -> ".join(f"{n.state.current_node.entity}@E{n.state.current_event}" for n in path[:6])
            + (" ..." if len(path) > 6 else ""),
            flush=True,
        )
        return best_leaf, path, path_state
    
    def _get_leaf_max_uct(self, leaf: MCTSNode) -> float:
        """Compute the max UCT value of a leaf (taking the best parent context)."""
        if leaf.visits == 0:
            return float('inf')
        
        if not leaf.parents:  # root node
            # Use the global total_simulations as the parent visit count
            return leaf.get_uct_value(self.config.c_param, self.total_simulations + 1)
        
        # Pick the parent that gives this leaf the largest UCT (the parent with the most visits)
        max_parent_visits = max(p.visits for p in leaf.parents)
        return leaf.get_uct_value(self.config.c_param, max_parent_visits)
    
    def _estimate_node_ucb(self, node: MCTSNode) -> float:
        """Estimate a node's UCB value (used for reverse path reconstruction)."""
        if node.visits == 0:
            return float('inf')
        # Use the global simulation count as an estimate of parent visits
        return node.get_uct_value(self.config.c_param, self.total_simulations + 1)
    
    def _expand(self, node: MCTSNode, path_state: PathState) -> Tuple[MCTSNode, PathState]:
        """
        Expand from the selected path state (as in the paper):

        - Pick a random untried MOVE/JUMP transition for this path state;
            transitions whose target is already on this path (an ancestor) are excluded as cycles (state.can_move_to).
        - Tried transitions are recorded per path state; a path state with no untried transitions is exhausted;
            a node leaves the frontier when all its path states are exhausted.
        - If the target (entity, event) node already exists: add a connecting edge and a new path state on it
            (statistics are not copied), and re-add the node to the frontier if it had left.

        Returns:
            (child_node, child_path_state); returns (node, path_state) if no expansion is possible.
        """
        # Full context of this path (tau_seen, path stack, visited nodes, partial dialogue H)
        parent_state_with_dialogue = self._accumulate_path_dialogue(path_state)
        
        all_available_actions = self._enumerate_all_actions(parent_state_with_dialogue)
        
        # Filter out actions already tried from this path state
        tried_action_strs = {str(a) for a in path_state.tried_actions}
        untried_actions = [a for a in all_available_actions if str(a) not in tried_action_strs]
        
        if not untried_actions:
            path_state.exhausted = True
            self._refresh_frontier(node)
            return node, path_state
        
        # Choose an untried transition at random, independent of the candidate enumeration order
        import random as _rng_expand
        action = _rng_expand.choice(untried_actions)
        path_state.tried_actions.append(action)
        if len(path_state.tried_actions) >= len(all_available_actions):
            path_state.exhausted = True
        
        try:
            next_state_with_dialogue = self._execute_exploration_action(parent_state_with_dialogue, action)
            
            # Node identity = (entity, event)
            node_key = self._get_node_key(next_state_with_dialogue)
            
            # Path-specific state: clear the dialogue (H is accumulated along the parent chain) and rollout counters
            child_state = copy.deepcopy(next_state_with_dialogue)
            child_state.dialogue = []
            child_state.ask_times = []
            child_state.used_facts = []
            child_state.facts_exposed = set()
            child_state.step_count = 0
            child_state.continuous_no_ask = 0
            child_state.backtrack_count = 0
            child_state.full_trajectory = []
            
            child_path_state = PathState(
                node=None,
                state=child_state,
                parent=path_state,
                action=action,
                context_key=_dialogue_hash(next_state_with_dialogue.dialogue),
            )
            
            existing_node = self.node_registry.get(node_key)
            if existing_node is not None and existing_node is not node:
                # Existing (entity, event) node: add a connecting edge + a new path state
                if not any(c is existing_node for c in node.children):
                    node.children.append(existing_node)
                if not any(p is node for p in existing_node.parents):
                    existing_node.parents.append(node)
                child_node = existing_node
                child_path_state.node = child_node
                child_node.path_states.append(child_path_state)
                print(
                    f"  [Join] Path reached existing node {child_node.state.current_node} "
                    f"(now {len(child_node.path_states)} path states, visits={child_node.visits})",
                    flush=True,
                )
            else:
                child_node = node.add_child(child_state, action)
                child_path_state.node = child_node
                child_node.path_states.append(child_path_state)
                self.node_registry[node_key] = child_node
            
            # The new path state is expandable -> the node (re-)enters the frontier
            self._refresh_frontier(child_node)
            self._refresh_frontier(node)
            
            # "Claim": if an earlier simulation generated QA in the same context, load it into this path state
            self._sync_qa_from_registry(child_path_state, next_state_with_dialogue)
            
            print(f"  Expansion: {node.state.current_node} --[{action}]--> {child_node.state.current_node}", flush=True)
            
            return child_node, child_path_state
        
        except Exception as e:
            print(f"Expansion failed: {e}")
            import traceback
            traceback.print_exc()
            path_state.exhausted = True
            self._refresh_frontier(node)
            return node, path_state

    def _sync_qa_from_registry(self, path_state: PathState, context_state: ExplorationState):
        """
        Sync QA from the global QA registry into the path state.
        Implements the "claim" logic: if an earlier simulation generated QA in the same context (position + previous dialogue + t_seen),
        load it into this path state's node_dialogue.

        context_state is the accumulated state when reaching this node (including dialogue along the ancestor path).
        """
        qa_key = self._get_qa_cache_key(context_state)
        if qa_key in self.state_qa_registry:
            q, a, facts = self.state_qa_registry[qa_key]
            if (q, a) not in path_state.node_dialogue:
                ask_time = float(context_state.t_seen)
                path_state.node_dialogue.append((q, a))
                path_state.node_ask_times.append(ask_time)
                path_state.node_used_facts.append(facts)
                print(f"    [QA Adoption] Path state at {context_state.current_node} adopted cached QA from registry (ask_time={ask_time:.1f}s)")

    def _find_path_state_for_sync(self, context_state: ExplorationState) -> Optional[PathState]:
        """Find the tree path state matching the rollout's current position (same node, same path, same previous dialogue)."""
        node = self.node_registry.get(self._get_node_key(context_state))
        if node is None:
            return None
        ctx = _dialogue_hash(context_state.dialogue)
        stack = list(context_state.forward_stack)
        for ps in node.path_states:
            if ps.context_key == ctx and list(ps.state.forward_stack) == stack:
                return ps
        return None
    
    # JUMP event window (consistent with data_loader.get_jump_candidates)
    JUMP_BACKWARD_MAX_DISTANCE = 5   # backward jump: target_event_id < current and distance <= 5
    JUMP_FORWARD_MAX_COUNT = 10      # forward jump: the nearest 10 future events
    MOVE_MAX_PER_NODE = 15           # number of MOVE neighbor candidates (same as the data_loader.get_move_candidates default)

    def _get_adjacent_candidates(
        self, state: ExplorationState
    ) -> List[Tuple[ActionType, NodeID]]:
        """
        Enumerate all neighbors of the current node (entity, event_id) as MOVE / JUMP candidates.

        Node definition: NodeID = (entity, event_id); the same entity in different events is a different node.

        Adjacency:
            - MOVE: entities in the same event directly connected to current_entity by a triple
                            (computed by data_loader.get_move_candidates; global triples first)
            - JUMP (shared-entity link, same entity across events): only if the current entity is in the search subset C;
                            up to 5 events backward and up to 10 events forward on its event timeline.
                            Cross-entity JUMPs are not allowed.

        Filtering:
            1. De-duplication: each target NodeID is kept once
                  (priority MOVE > same-entity JUMP > core-entity JUMP).
            2. Cycles: already-visited nodes are filtered via state.can_move_to().

        Notes:
            - The window is based on event-id distance (consistent with _validate_action), not on t_seen,
                allowing a small look-back; temporal monotonicity is enforced by _validate_action.

        Returns:
            List of (ActionType, NodeID) candidates.
        """
        candidates: List[Tuple[ActionType, NodeID]] = []
        current_event_id = state.current_event
        current_entity = state.current_node.entity

        # 1. MOVE: other entities in the same event adjacent to the current entity via triples
        for target_node, _relation in self.graph.get_move_candidates(
            state.current_node, max_count=self.MOVE_MAX_PER_NODE
        ):
            if target_node.entity == current_entity:
                continue
            candidates.append((ActionType.MOVE, target_node))

        # 2. JUMP (shared-entity link): only if the current entity is in the search subset C (core_entities),
        #    jump to the same entity's node in another event (paper Sec. 3.2 / App. search-entities).
        #    Cross-entity JUMPs to arbitrary core entities and same-entity JUMPs of non-core
        #    entities are not generated, since neither is a shared-entity link in the graph.
        if self.graph.is_core_entity(current_entity):
            for target_eid in self._jump_event_window(current_entity, current_event_id):
                candidates.append(
                    (ActionType.JUMP, NodeID(entity=current_entity, event_id=target_eid))
                )

        # De-duplication + cycle filtering (keep enumeration order, first come first served)
        seen: Set[NodeID] = set()
        filtered: List[Tuple[ActionType, NodeID]] = []
        for atype, target in candidates:
            if target == state.current_node:
                continue
            if target in seen:
                continue
            if not state.can_move_to(target):
                continue
            seen.add(target)
            filtered.append((atype, target))

        return filtered

    def _jump_event_window(self, entity: str, current_event_id: int) -> List[int]:
        """
        Compute the valid target events for an entity within the JUMP window.

        Window semantics:
            - backward: events of the entity with e2 < current and current - e2 <= 5
            - forward : the nearest 10 events of the entity with e2 > current

        Order: backward first (nearest first), then forward (earliest first).
        """
        all_events = self.graph.get_entity_events(entity)
        backward = sorted(
            [e for e in all_events
             if e < current_event_id and current_event_id - e <= self.JUMP_BACKWARD_MAX_DISTANCE],
            reverse=True,
        )
        forward = sorted([e for e in all_events if e > current_event_id])[: self.JUMP_FORWARD_MAX_COUNT]
        return backward + forward

    def _enumerate_all_actions(self, state: ExplorationState) -> List[Action]:
        """
        Enumerate all possible exploration actions (for the MCTS expansion phase).

        MOVE / JUMP candidates are generated from the current node's neighbors with no hard count cap;
        BACKTRACK is not enumerated here (it is only chosen by the policy during simulation).
        """
        actions: List[Action] = []
        for atype, target in self._get_adjacent_candidates(state):
            actions.append(
                Action(
                    exploration_action=atype,
                    target_node=target,
                    target_entity=target.entity if atype == ActionType.JUMP else None,
                )
            )
        return actions
    
    def _execute_exploration_action(
        self,
        state: ExplorationState,
        action: Action
    ) -> ExplorationState:
        """Execute an exploration action and return the new state.

        t_seen semantics: always updated monotonically using the target event's end time (seconds);
        BACKTRACK does not change t_seen (the knowledge horizon never shrinks).
        """
        next_state = copy.deepcopy(state)

        if action.exploration_action in (ActionType.MOVE, ActionType.JUMP):
            target_event = self.graph.events.get(action.target_node.event_id)
            event_end = float(target_event.end) if target_event else None
            next_state.move_to(action.target_node, event_end_time=event_end)
        elif action.exploration_action == ActionType.BACKTRACK:
            # If BACKTRACK jumps to a sibling internally, target_node only updates the position, not t_seen
            next_state.backtrack(action.target_node)
            # Explicitly report degradation: a target was given but we only backtracked without jumping to it
            if action.target_node is not None and next_state.last_backtrack_status == "fallback":
                print(
                    f"  [BACKTRACK] target {action.target_node} already on the path stack/visited; "
                    f"backtracked without jumping (current_node={next_state.current_node})"
                )

        return next_state
    
    def _validate_action(self, state: ExplorationState, action: Action) -> Optional[str]:
        """
        Validate an action.
        
        Returns:
            None if valid
            An error message string if invalid
        """
        if action.exploration_action == ActionType.MOVE:
            # MOVE must stay within the same event
            if action.target_node and action.target_node.event_id != state.current_event:
                return f"MOVE action must stay within the same event. Current event: E{state.current_event}, target: E{action.target_node.event_id}"
        
        elif action.exploration_action == ActionType.JUMP:
            # JUMP rules:
            # - backward: within the last 5 events
            # - forward: any future event
            if action.target_node:
                current_event_id = state.current_event
                target_event_id = action.target_node.event_id
                current_entity = state.current_node.entity
                # JUMP only follows shared-entity links: same core entity, different event
                if action.target_node.entity != current_entity:
                    return (
                        f"JUMP must stay on the same entity ({current_entity}); "
                        f"target entity {action.target_node.entity} differs. Use MOVE within an event."
                    )
                if not self.graph.is_core_entity(current_entity):
                    return f"JUMP is only available for search entities; {current_entity} is not one."
                if target_event_id == current_event_id:
                    return "JUMP must go to a different event."

                if target_event_id < current_event_id:
                    # Backward jump: check it is within 5 events
                    if current_event_id - target_event_id > 5:
                        return f"JUMP backward limited to 5 events. Current: E{current_event_id}, target: E{target_event_id} (distance: {current_event_id - target_event_id})"
                # Forward jump: unrestricted
        
        # Every action must be checked for cycles
        if action.target_node and not state.can_move_to(action.target_node):
            return f"Action would create a cycle. Node {action.target_node} is already in the exploration path."
        
        return None  # valid
    
    # The only runtime entry point for adding a root is
    # _dynamic_add_root -> _add_new_root_at_event(entity, event).

    def _add_new_root_at_event(self, entity_name: str, event_id: int) -> bool:
        """Add a new root node at the given event."""
        # Check whether this (entity, event) is already a root
        node_id_str = f"{entity_name}@E{event_id}"
        if any(str(root.state.current_node) == node_id_str for root in self.roots):
            return False
        
        if entity_name not in self.graph.core_entities:
            return False
        
        if event_id not in self.graph.events:
            return False
        
        # Create the initial state
        event = self.graph.events[event_id]
        initial_state = ExplorationState(
            current_node=NodeID(entity_name, event_id),
            current_event=event_id,
            t_seen=event.end  # end timestamp of this event (seconds)
        )
        
        node_key = self._get_node_key(initial_state)
        existing_node = self.node_registry.get(node_key)
        if existing_node is not None:
            # This (entity, event) node was already reached by another path: statistics are shared per node,
            # so only a new root path state (parent=None) is added and the node is registered as a root.
            existing_node.is_root = True
            self._attach_root_path_state(existing_node, initial_state)
            if not any(r is existing_node for r in self.roots):
                self.roots.append(existing_node)
            self.global_node_visits[str(initial_state.current_node)] += 1
            return True

        # Create the root node
        root_node = MCTSNode(
            state=initial_state,
            parents=[],
            action=None,
            is_root=True,
            depth=0
        )
        self._attach_root_path_state(root_node, initial_state)

        self.roots.append(root_node)
        if root_node not in self.leaves:
            self.leaves.append(root_node)  # add to the global leaf set

        # Register the node
        self.node_registry[node_key] = root_node
        
        # Record the visit count of the new root
        self.global_node_visits[str(initial_state.current_node)] += 1
        
        return True
    
    def _accumulate_path_dialogue(self, path_state: PathState) -> ExplorationState:
        """
        Build the full state of this path: start from the path state's ExplorationState and
        accumulate the partial dialogue H (questions, answers, timestamps, related facts) along the parent chain.
        """
        state = copy.deepcopy(path_state.state)
        
        accumulated_dialogue = []
        accumulated_ask_times = []
        accumulated_used_facts = []
        
        for ps in path_state.chain():
            accumulated_dialogue.extend(ps.node_dialogue)
            accumulated_ask_times.extend(ps.node_ask_times)
            accumulated_used_facts.extend(ps.node_used_facts)

        state.dialogue = accumulated_dialogue
        state.ask_times = accumulated_ask_times
        state.used_facts = accumulated_used_facts
        state.ask_count = len(accumulated_dialogue)

        # Rebuild facts_exposed (F_exp) from the accumulated used_facts
        rebuilt_exposed: Set[str] = set()
        for fact_list in accumulated_used_facts:
            if fact_list:
                rebuilt_exposed.update(fact_list)
        state.facts_exposed = rebuilt_exposed

        return state
    
    def _simulate(self, node: MCTSNode, path: List[MCTSNode], iteration: int = 0,
                  path_state: Optional[PathState] = None) -> float:
        """
        Run a simulation (rollout).
        
        Args:
            node: start node
            path: full path from the root to node (used to accumulate dialogue)
            iteration: current iteration (for logging)
        
        Flow:
        1. Run the rollout; QA is generated at ASK steps
        2. Collect the generated Q&A
        3. Call the judge
        4. Return the reward
        """
        # Whether the simulation starts from a real root
        is_actual_root = (len(path) == 1 and not path[0].parents)
        is_from_root = True  # always True, since the simulation starts here
        
        # Accumulate dialogue using the selected path state
        if path_state is None:
            path_state = node.path_states[0]
        state = self._accumulate_path_dialogue(path_state)
        
        # Print simulation start info
        print(f"\n  === Simulation from {node.state.current_node} ===", flush=True)
        print(f"  Path from root ({len(path)} nodes): {' -> '.join([str(n.state.current_node) for n in path[:5]])}{' ...' if len(path) > 5 else ''}", flush=True)
        print(f"  Inherited dialogues: {state.ask_count} turns (from path accumulation)", flush=True)
        
        # Show the inherited dialogue (full content)
        if state.dialogue:
            print(f"  [Inherited Dialogue Content]:")
            for i, (q, a) in enumerate(state.dialogue, 1):
                print(f"    Turn {i}: Q: {q}")
                print(f"            A: {a}")
        
        print(f"  Dialogue turns remaining: {self.config.max_ask_count - state.ask_count}/{self.config.max_ask_count}", flush=True)
        print(f"  Event: {state.current_event}, t_seen={state.t_seen:.1f}s", flush=True)
        
        # Record the number of inherited turns (before the rollout starts)
        inherited_dialogue_count = state.ask_count
        
        import time
        t_rollout_start = time.time()

        # **Key check**: if the dialogue limit is already reached, evaluate the existing dialogue directly
        if state.ask_count >= self.config.max_ask_count:
            print(f"  [Early Stop] Dialogue limit reached, evaluating existing {state.ask_count} turns", flush=True)
            if state.dialogue:
                t_judge_start = time.time()
                judge_reward = self._evaluate_with_judge(state, [], is_from_root)
                reward = self._apply_time_coverage_reward(judge_reward, state)
                t_now = time.time()
                self.last_sim_times = {
                    'total': t_now - t_rollout_start,
                    'rollout_pure': t_judge_start - t_rollout_start,
                    'qa_generation': 0.0,
                    'planning': 0.0,
                    'judge': t_now - t_judge_start,
                }
                print(
                    f"  Reward for existing dialogue: judge={judge_reward:.4f}, "
                    f"weighted={reward:.4f}",
                    flush=True,
                )
                if self.logger:
                    self.logger.log_simulation_result(
                        iteration=iteration,
                        node_state=node.state,
                        final_state=state,
                        trajectory=[],
                        reward=reward,
                        is_from_root=is_from_root,
                        judge_reward=judge_reward,
                        judge_valid=getattr(self, 'last_judge_valid', None),
                        time_coverage=self.last_time_coverage,
                        combined_score=reward,
                    )
            else:
                reward = 0.0
                self._set_last_reward_components(0.0, 0.0, {})
                self.last_sim_times = {
                    'total': time.time() - t_rollout_start,
                    'rollout_pure': time.time() - t_rollout_start,
                    'qa_generation': 0.0,
                    'planning': 0.0,
                    'judge': 0.0,
                }
                print(f"  No dialogue to evaluate, reward=0", flush=True)
            return reward
        
        trajectory = []
        # ask_marks is deprecated - QA is now generated on the fly, no marks needed
        
        step = 0
        max_steps = self.config.max_depth
        total_dialogue_limit = self.rollout_simulator.config.max_dialogue_turns
        dynamic_dialogue_limit = total_dialogue_limit # dynamic dialogue-turn limit (updated by planning)
        
        # Cumulative timing
        total_qa_time = 0.0
        total_planning_time = 0.0
        
        while step < max_steps and not self._is_terminal_state(state):
            # Check whether the dialogue-turn limit is reached (using the dynamic limit)
            if state.ask_count >= dynamic_dialogue_limit:
                print(f"    Rollout reached dynamic limit ({dynamic_dialogue_limit} turns), stopping.", flush=True)
                break
            
            # Retry mechanism (the LLM may still return an invalid action despite pre-filtering)
            MAX_RETRIES = 3
            action = None
            should_ask = False
            retry_count = 0
            error_feedback = None
            
            while retry_count < MAX_RETRIES:
                seen_time_ask_count = self._count_asks_at_time(state, state.t_seen)
                current_event_ask_capped = seen_time_ask_count >= self.config.max_asks_per_event
                event_cap_feedback = None
                if current_event_ask_capped:
                    event_cap_feedback = (
                        f"Current seen time {float(state.t_seen):.1f}s already has "
                        f"{seen_time_ask_count}/{self.config.max_asks_per_event} ASK turns. "
                        "If your chosen action does not advance the seen time, you MUST NOT use "
                        "dialogue_action='ASK'. Continue navigation with MOVE/JUMP/BACKTRACK; "
                        "ASK is allowed only if the chosen action reaches a later time point. "
                        "Do not STOP solely because this time point is capped."
                    )

                # [Hard check] if the planned target length is reached, force STOP
                dialogue_action_str = None
                if dynamic_dialogue_limit < total_dialogue_limit:  # i.e., a plan exists
                    if state.ask_count >= dynamic_dialogue_limit:
                        dialogue_action_str = "STOP"
                        print(f"    [Plan Enforcement] Reached planned length {dynamic_dialogue_limit}, forcing STOP.", flush=True)
                        candidate_actions = []
                
                # Policy decision: get candidate actions (pre-filtered)
                # ask_nodes is deprecated; the policy does not need ASK marks (QA is generated on the fly)
                if dialogue_action_str is None:
                    combined_feedback = error_feedback
                    if event_cap_feedback:
                        combined_feedback = (
                            event_cap_feedback
                            if not combined_feedback
                            else f"{combined_feedback}\n{event_cap_feedback}"
                        )
                    candidate_actions, dialogue_action_str = self._policy_decide_action_and_ask(
                        state, [], combined_feedback  # pass an empty list
                    )
                
                # Print all candidate actions (with detailed scores)
                if candidate_actions:
                    print(f"    [Policy] Dialogue Decision: {dialogue_action_str}, {len(candidate_actions)} candidate actions:", flush=True)
                    # Precompute UCT-related statistics
                    C = 0.5
                    current_node_id_str = str(state.current_node)
                    edge_stats = self.global_edge_visits.get(current_node_id_str, {})
                    
                    for i, cand in enumerate(candidate_actions, 1):
                        target_str = str(cand.target_node) if cand.target_node else "NONE"
                        target_node_id_str = str(cand.target_node) if cand.target_node else "NONE"
                        visits = edge_stats.get(target_node_id_str, 0)
                        expl_score = 1.0 / (visits + 1)
                        uct = cand.action_score + C * expl_score
                        
                        print(f"      {i}. {cand.exploration_action.name}→{target_str} | Score:{cand.action_score:.2f} Visits:{visits} Expl:{expl_score:.2f} UCT:{uct:.2f}", flush=True)
                else:
                    print(f"    [Policy] Dialogue Decision: {dialogue_action_str}, No candidate actions", flush=True)
                
                # Choose the best action (UCT-like)
                action = None
                best_combined_score = -1.0
                best_action_score = 0.0
                best_expl_score = 0.0
                best_visits = 0
                
                if candidate_actions:
                    C = 0.5
                    current_node_id_str = str(state.current_node)
                    edge_stats = self.global_edge_visits.get(current_node_id_str, {})
                    
                    for cand in candidate_actions:
                        target_node_id_str = str(cand.target_node) if cand.target_node else "NONE"
                        visits = edge_stats.get(target_node_id_str, 0)
                        exploration_score = 1.0 / (visits + 1)
                        combined_score = cand.action_score + C * exploration_score
                        
                        if combined_score > best_combined_score:
                            best_combined_score = combined_score
                            action = cand
                            best_action_score = cand.action_score
                            best_expl_score = exploration_score
                            best_visits = visits

                # STOP check: if only the current event is fully asked but valid exploration actions remain, do not stop here.
                # Keep executing actions (without ASK) so the rollout can MOVE to a JUMP-able entity or JUMP directly
                # to a new event; the rollout only ends when no action is available.
                if dialogue_action_str == "STOP":
                    if current_event_ask_capped and action is not None:
                        print(
                            f"    [Time ASK Cap] Policy chose STOP at capped t_seen={float(state.t_seen):.1f}s, "
                            "but valid navigation exists; forcing CONTINUE to seek a later time.",
                            flush=True,
                        )
                        dialogue_action_str = "CONTINUE"
                    else:
                        print(f"    [Rollout] Stopped by Policy decision (content sufficient).", flush=True)
                        break

                should_ask = (dialogue_action_str == "ASK")
                target_ask_time = self._effective_ask_time_after_action(state, action)
                target_time_ask_count = self._count_asks_at_time(state, target_ask_time)
                if should_ask and target_time_ask_count >= self.config.max_asks_per_event:
                    print(
                        f"    [Time ASK Cap] t_seen={target_ask_time:.1f}s already has "
                        f"{target_time_ask_count}/{self.config.max_asks_per_event} ASK turns; "
                        "forcing CONTINUE for this step.",
                        flush=True,
                    )
                    should_ask = False
                
                # Second validation (double check)
                if action:
                    validation_error = self._validate_action(state, action)
                    if validation_error is None:
                        # Valid, leave the retry loop
                        break
                    else:
                        # Invalid, record and retry
                        retry_count += 1
                        error_feedback = validation_error
                        print(f"    [Retry {retry_count}/{MAX_RETRIES}] Invalid action: {validation_error}", flush=True)
                else:
                    # No available action
                    break
            
            # Check whether we exited because of STOP
            if dialogue_action_str == "STOP":
                break
            
            # Check whether the max number of retries was exceeded
            if retry_count >= MAX_RETRIES:
                print(f"    [Rollout] Max retries reached, ending simulation.", flush=True)
                break
            
            # Execute the valid action
            if action:
                # Record the edge visit
                current_node_id_str = str(state.current_node)
                target_node_id_str = str(action.target_node) if action.target_node else "NONE"
                if current_node_id_str not in self.global_edge_visits:
                    self.global_edge_visits[current_node_id_str] = {}
                self.global_edge_visits[current_node_id_str][target_node_id_str] = \
                    self.global_edge_visits[current_node_id_str].get(target_node_id_str, 0) + 1
                
                # Update the total score (action scores only)
                action.virtual_score = action.action_score
                
                # Print detailed UCT info
                expl_bonus = 0.5 * best_expl_score # C * exploration_score
                print(f"    [Rollout Step {step+1}] Action: {str(action)}, ASK: {should_ask}, "
                      f"PredScore: {action.virtual_score:.2f} (Action Score), "
                      f"UCT: {best_combined_score:.2f} (Action:{best_action_score:.2f} + Expl:{expl_bonus:.2f}, Visits:{best_visits})", flush=True)
                
                # Execute the action
                next_state = self._execute_exploration_action(state, action)
                
                # Record the full trajectory
                next_state.full_trajectory.append(action)
                
                # Update counters
                next_state.step_count += 1
                # continuous_no_ask and ask_count are updated automatically by add_dialogue_turn()
                if not should_ask:
                    next_state.continuous_no_ask += 1
                
                # Actual ask_time of this turn:
                # semantically the question is asked after the latest observed video time, so t_seen is recorded.
                actual_ask_time = float(next_state.t_seen)
                
                # Record the trajectory
                # Performance: keep only the fields read downstream, to avoid deep-copying the full
                # ExplorationState (it carries visited_nodes_ever / forward_stack etc., which grow with
                # the rollout; two deepcopies per step would be O(rollout^2) memory/CPU).
                # Consumers:
                #   * mcts_tree_v2._simulate / _heuristic_reward only read state_after.current_event
                #   * judge_evaluator._build_*_prompt only reads state_after.current_event
                #   * judge_evaluator also stringifies f"{state_after}"; SimpleNamespace keeps
                #     this compatible (short repr, same attribute access).
                #   * 'state_before' is not read anywhere and is omitted to keep the trajectory small.
                from types import SimpleNamespace as _Snap
                state_after_snap = _Snap(
                    current_event=next_state.current_event,
                    current_node=next_state.current_node,
                )
                trajectory.append({
                    'step': step,
                    'action': action,
                    'should_ask': should_ask,
                    # Keep the key name 'state_after' for compatibility with judge_evaluator / _heuristic_reward
                    'state_after': state_after_snap,
                    'ask_time': actual_ask_time if should_ask else None,
                    # judge_evaluator._build_*_prompt uses step.get('exploration_action') /
                    # step.get('target') to build hints such as "Step N: MOVE→Argentina@E5", so the
                    # stringified fields are filled in from the action here (otherwise the judge LLM
                    # would only see "UNKNOWN→?" for every step).
                    'exploration_action': (
                        action.exploration_action.name
                        if action.exploration_action is not None else 'UNKNOWN'
                    ),
                    'target': (
                        str(action.target_node) if action.target_node is not None else '?'
                    ),
                })
                
                # **Generate QA immediately** (if marked ASK)
                if should_ask:
                    print(f"    [Immediate ASK] Generating Q&A for turn {len(state.dialogue)+1}...", flush=True)
                    
                    # Collect info on explored events
                    event_summaries = []
                    visited_events = set()
                    for traj_step in trajectory:
                        state_after = traj_step.get('state_after')
                        if state_after and state_after.current_event not in visited_events:
                            visited_events.add(state_after.current_event)
                            evt = self.graph.events.get(state_after.current_event)
                            if evt:
                                event_summaries.append({
                                    'event_id': evt.event_id,
                                    'time': evt.start,
                                    'summary': evt.summary if evt.summary else evt.title
                                })
                    
                    print(f"    [Context] {len(state.dialogue)} previous turns, {len(event_summaries)} events collected", flush=True)
                    
                    # Call QA generation immediately
                    t_qa_start = time.time()
                    try:
                        # 1. Check the cache first
                        # Note: a temporary context state is needed to compute the cache key
                        temp_context_state = copy.copy(next_state)
                        temp_context_state.dialogue = state.dialogue
                        qa_key = self._get_qa_cache_key(temp_context_state)
                        
                        if not hasattr(self, '_qa_cache_hits'):
                            self._qa_cache_hits = 0
                            self._qa_cache_total = 0
                        
                        self._qa_cache_total += 1
                        if qa_key in self.state_qa_registry:
                            self._qa_cache_hits += 1
                            q, a, used_facts = self.state_qa_registry[qa_key]
                            hit_rate = self._qa_cache_hits / self._qa_cache_total * 100
                            print(f"    [QA Cache Hit] Reusing {qa_key} (Hit rate: {hit_rate:.1f}%)", flush=True)
                        else:
                            # Log cache miss
                            hit_rate = (self._qa_cache_hits / self._qa_cache_total * 100) if self._qa_cache_total > 0 else 0
                            print(f"    [QA Cache Miss] Generating new QA for {qa_key} (Hit rate: {hit_rate:.1f}%)", flush=True)
                            
                            # 2. Generate a new QA (fetch the plan first to guide generation)
                            current_plan = {}
                            try:
                                # Check whether the registry already has a plan for the current state
                                event_ids = sorted([node.event_id for node in state.forward_stack])
                                dialogue_str = str(state.dialogue)
                                plan_key = f"Events:{event_ids}_Dialogue:{dialogue_str}"
                                current_plan = self.planning_registry.get(plan_key)
                                
                                # No plan found: this is the first time this rollout needs a plan, so generate the initial plan
                                if not current_plan:
                                    current_plan = self._generate_dialogue_plan_internal(state, trajectory, event_summaries)
                                    # Cache the generated plan
                                    self.planning_registry[plan_key] = current_plan
                            except Exception as _plan_err:
                                # Planning failures must not block QA generation, but are logged for debugging
                                print(
                                    f"    [Warning] Initial plan generation failed: "
                                    f"{type(_plan_err).__name__}: {_plan_err}",
                                    flush=True,
                                )
                                current_plan = current_plan or {}
                            
                            q, a, used_facts = self._generate_qa_at_mark(
                                next_state.current_node,
                                actual_ask_time,
                                state.dialogue,  # existing dialogue
                                planned_topic=current_plan.get('overall_narrative', ""),
                                previous_events=event_summaries,
                                dialogue_plan=current_plan  # full plan
                            )
                            # Write to cache
                            self.state_qa_registry[qa_key] = (q, a, used_facts)
                        
                        # Add to next_state (since state = next_state afterwards)
                        # Note: add_dialogue_turn already handles ask_times and ask_count.
                        # actual_ask_time is passed explicitly so ask_times match the semantic timestamps in logs/datasets.
                        next_state.add_dialogue_turn(q, a, used_facts, ask_time=actual_ask_time)
                        
                        # 3. Hot-sync: if the rollout's current position is exactly a tree path state (same node, same path,
                        #    same previous dialogue), sync the QA into that path state (path-specific H, not shared across paths)
                        target_ps = self._find_path_state_for_sync(temp_context_state)
                        if target_ps is not None and (q, a) not in target_ps.node_dialogue:
                            target_ps.node_dialogue.append((q, a))
                            target_ps.node_ask_times.append(actual_ask_time)
                            target_ps.node_used_facts.append(used_facts)
                            node_id = target_ps.node.state.current_node
                            print(f"    [Hot-Sync] Synced QA #{len(target_ps.node_dialogue)} to path state at {node_id.entity}@E{node_id.event_id}", flush=True)
                        
                        # Print
                        print(f"    Q: {q}", flush=True)
                        print(f"    A: {a}", flush=True)
                        print(f"    [Meta] ask_time={actual_ask_time:.1f}s, facts={len(used_facts)}", flush=True)
                        
                        # Accumulate QA generation time
                        total_qa_time += time.time() - t_qa_start
                        
                        # **Dynamically update the dialogue plan** (after each ASK)
                        if len(next_state.dialogue) < self.config.max_ask_count:  # update the plan only while below the max number of turns
                            t_plan_start = time.time()
                            try:
                                # Get the previous plan.
                                # Key point: prev_plan_key must use state.forward_stack and state.dialogue *as of entering this step*,
                                # so it matches the curr_plan_key written at the end of the previous ASK (whose next_state == current state).
                                prev_event_ids = sorted([n.event_id for n in state.forward_stack])
                                prev_dialogue_str = str(state.dialogue)  # equivalent to next_state.dialogue[:-1]
                                prev_plan_key = f"Events:{prev_event_ids}_Dialogue:{prev_dialogue_str}"
                                previous_plan = self.planning_registry.get(prev_plan_key)

                                # Decide whether an update is needed; if so, generate a new plan
                                dialogue_plan = self._generate_or_keep_plan(next_state, trajectory, event_summaries, previous_plan)

                                # Cache the new plan keyed by next_state's forward_stack + dialogue, so that
                                # the next step (where state.forward_stack == the current next_state.forward_stack) hits it.
                                curr_event_ids = sorted([n.event_id for n in next_state.forward_stack])
                                curr_dialogue_str = str(next_state.dialogue)
                                curr_plan_key = f"Events:{curr_event_ids}_Dialogue:{curr_dialogue_str}"
                                self.planning_registry[curr_plan_key] = dialogue_plan
                                
                                optimal_length = dialogue_plan.get('optimal_length', self.config.max_ask_count)
                                overall_narrative = dialogue_plan.get('overall_narrative', '')
                                
                                # Update the dynamic limit
                                dynamic_dialogue_limit = optimal_length
                                print(f"    [Dynamic Plan] Target {optimal_length} total turns, limit updated", flush=True)
                            except Exception as e:
                                print(f"    [Warning] Planning update failed: {e}", flush=True)
                            finally:
                                # Accumulate planning time
                                total_planning_time += time.time() - t_plan_start
                        
                        # **Dynamic termination check**
                        # Stop immediately once the planned turn limit is reached or exceeded
                        if len(next_state.dialogue) >= dynamic_dialogue_limit:
                            print(f"    [Dynamic Stop] Reached planned limit ({dynamic_dialogue_limit} turns). Stopping rollout.", flush=True)
                            
                            # If the limit is exceeded (because the plan changed), truncate
                            if len(next_state.dialogue) > dynamic_dialogue_limit:
                                print(f"    [Truncation] Limit dropped to {dynamic_dialogue_limit}, truncating {len(next_state.dialogue)}->{dynamic_dialogue_limit}", flush=True)
                                next_state.dialogue = next_state.dialogue[:dynamic_dialogue_limit]
                                next_state.ask_times = next_state.ask_times[:dynamic_dialogue_limit]
                                next_state.used_facts = next_state.used_facts[:dynamic_dialogue_limit]
                                next_state.ask_count = dynamic_dialogue_limit
                            
                            # End the rollout early
                            # state must be updated first, otherwise this last turn would be lost
                            state = next_state
                            break
                        
                    except Exception as e:
                        print(f"    [Error] QA generation failed: {e}", flush=True)
                        # On error, add no dialogue and keep exploring;
                        # continuous_no_ask is incremented so a failed question is not counted as an ASK,
                        # which keeps the consecutive-no-ASK termination condition working.
                        next_state.continuous_no_ask += 1
                
                state = next_state
            if action is None:
                break
            step += 1
        
        # Rollout finished
        total_dialogue_turns = len(state.dialogue)
        print(f"  Rollout completed: {step} steps, {total_dialogue_turns} dialogue turns generated ⏱️  {time.time()-t_rollout_start:.2f}s", flush=True)
        
        # Show an overview of the generated dialogue
        if total_dialogue_turns > 0:
            # Collect visited events
            visited_events = {}
            for node_id in state.forward_stack:
                eid = node_id.event_id
                if eid not in visited_events:
                    evt = self.graph.events.get(eid)
                    if evt:
                        visited_events[eid] = evt.title if evt.title else evt.summary[:50] if evt.summary else f"Event {eid}"
            
            print(f"\n  [Dialogue Generated] ({total_dialogue_turns} turns)", flush=True)
            print(f"  Visited events: {len(visited_events)}", flush=True)
            print(f"  Event list: {', '.join([f'E{eid}({title})' for eid, title in sorted(visited_events.items())])}", flush=True)
            print(f"", flush=True)
            
            for i, ((q, a), ask_time) in enumerate(zip(state.dialogue, state.ask_times), 1):
                # Print the full dialogue (with timestamps)
                print(f"  Turn {i} (at {ask_time:.1f}s): Q: {q}", flush=True)
                print(f"          A: {a}", flush=True)
        
            # Call the judge (on the truncated state), then weight time coverage into the reward.
            # Note: the reward returned to search / backprop is already the weighted reward;
            # the raw judge reward is kept in self.last_judge_reward and the simulation log.
            t_judge_start = time.time()
            judge_reward = self._evaluate_with_judge(state, trajectory, is_from_root)
            reward = self._apply_time_coverage_reward(judge_reward, state)
            print(
                f"  [Reward] judge={judge_reward:.4f}, "
                f"time_coverage={self.last_time_coverage.get('score', 0.0):.4f}, "
                f"weighted={reward:.4f} (used for backprop)",
                flush=True,
            )
            
            # Record detailed timing of each simulation stage
            t_now = time.time()
            t_judge = t_now - t_judge_start
            t_total_rollout = t_judge_start - t_rollout_start
            t_pure_rollout = t_total_rollout - total_qa_time - total_planning_time
            
            self.last_sim_times = {
                'total': t_now - t_rollout_start,
                'rollout_pure': t_pure_rollout,     # pure exploration decision time
                'qa_generation': total_qa_time,      # cumulative QA generation time
                'planning': total_planning_time,     # cumulative planning time
                'judge': t_judge                     # judge evaluation time
            }
            
            # Print detailed timing
            print(f"\n  ⏱️  Time Breakdown:", flush=True)
            print(f"    Pure Rollout: {t_pure_rollout:.2f}s", flush=True)
            print(f"    QA Generation: {total_qa_time:.2f}s", flush=True)
            print(f"    Planning: {total_planning_time:.2f}s", flush=True)
            print(f"    Judge: {t_judge:.2f}s", flush=True)
            print(f"    Total: {t_now - t_rollout_start:.2f}s", flush=True)
            
            # Log simulation details (if the logger supports it)
            if self.logger:
                self.logger.log_simulation_result(
                    iteration=iteration,
                    node_state=node.state,
                    final_state=state,
                    trajectory=trajectory,
                    reward=reward,
                    is_from_root=is_from_root,
                    judge_reward=judge_reward,
                    judge_valid=getattr(self, 'last_judge_valid', None),
                    time_coverage=self.last_time_coverage,
                    combined_score=reward,
                )
        else:
            # No dialogue generated: reward=0, and reset last_sim_times so the
            # main search loop does not report the previous simulation's timing for this iteration.
            reward = 0.0
            self._set_last_reward_components(0.0, 0.0, {})
            self.last_sim_times = {
                'total': time.time() - t_rollout_start,
                'rollout_pure': time.time() - t_rollout_start - total_qa_time - total_planning_time,
                'qa_generation': total_qa_time,
                'planning': total_planning_time,
                'judge': 0.0,
            }
            print("  No dialogue generated, reward=0")
        
        # Cache the result (disabled)
        # self.rollout_cache[cache_key] = {
        #     'reward': reward,
        #     'final_state': state,
        #     'trajectory': trajectory
        # }
        
        
        return reward
    
    def _match_action_target(
        self,
        target_str: str,
        exp_type: ActionType,
        possible_actions: List[Action],
    ) -> Optional[NodeID]:
        """Resolve the LLM's action_target string back to a NodeID in possible_actions.

        Matching priority (strict to loose, to avoid substring mismatches such as "John" -> "Johnson@E5"):
            1. full "entity@E<id>" match (both entity and event_id equal)
            2. exact equality with str(target_node)
            3. exact entity-name match only (first candidate of the same exp_type; if several events exist,
                  pick the one whose event_id is closest to the event parsed from target_str, else the first)

        All matching is done among candidates of the same exp_type, falling back to all candidates if needed.
        """
        target_str = (target_str or "").strip()
        if not target_str:
            return None

        parsed_entity: Optional[str] = None
        parsed_event: Optional[int] = None
        if "@E" in target_str:
            try:
                parsed_entity, ev_str = target_str.rsplit("@E", 1)
                parsed_event = int(ev_str.strip().rstrip(",.;"))
                parsed_entity = parsed_entity.strip()
            except (ValueError, IndexError):
                parsed_entity, parsed_event = None, None

        type_filtered = [pa for pa in possible_actions if pa.exploration_action == exp_type]
        if not type_filtered:
            type_filtered = possible_actions  # fall back to all candidates if none of this type

        # 1. Exact entity + event_id match
        if parsed_entity is not None and parsed_event is not None:
            for pa in type_filtered:
                tn = pa.target_node
                if tn is not None and tn.entity == parsed_entity and tn.event_id == parsed_event:
                    return tn

        # 2. Exact equality with str(target_node)
        for pa in type_filtered:
            if pa.target_node is not None and str(pa.target_node) == target_str:
                return pa.target_node

        # 3. Exact entity-name match only (no substring matching)
        entity_only = parsed_entity if parsed_entity is not None else target_str
        entity_only = entity_only.strip().rstrip(",.;")
        entity_matches = [
            pa for pa in type_filtered
            if pa.target_node is not None and pa.target_node.entity == entity_only
        ]
        if entity_matches:
            return entity_matches[0].target_node

        return None

    def _policy_decide_action_and_ask(
        self,
        state: ExplorationState,
        ask_marks: List[NodeID] = None,
        error_feedback: Optional[str] = None
    ) -> Tuple[Optional[Action], bool]:
        """
        Policy decision: choose an exploration action + whether to ASK.
        
        Args:
            state: current exploration state
            ask_marks: nodes already marked ASK in this rollout
            error_feedback: error feedback on the previous action (for retries)
        
        Notes:
        1. Only MOVE/JUMP (and BACKTRACK) actions are generated, never ADD_ROOT (roots are added outside simulation)
        2. Random choices use random.choice with a fixed seed
        3. Guarantees at least 3 dialogue turns (ASK is forced in the first 3 steps)
        """
        import random
        
        if ask_marks is None:
            ask_marks = []
        
        # Enumerate MOVE/JUMP actions
        possible_actions = []
        
        # Visit-frequency feedback for the prompt: global visit counts of every candidate
        # target shown to the policy (MOVE / JUMP targets and BACKTRACK siblings)
        relevant_visits = {}
        
        # 1. MOVE / JUMP: generated from the current node's neighbors (JUMP only for the same core entity across events)
        for atype, target_node in self._get_adjacent_candidates(state):
            possible_actions.append(Action(
                exploration_action=atype,
                target_node=target_node,
                target_entity=target_node.entity if atype == ActionType.JUMP else None
            ))
        
        # 3. BACKTRACK: go back to the parent and jump to a neighbor of the parent,
        # in a single step (backtrack + jump to sibling).
        # Strict semantics: sibling = an entity directly connected to the parent entity by a triple (same rule as MOVE candidates)
        if len(state.forward_stack) > 1:
            parent_node = state.forward_stack[-2]
            siblings: List[NodeID] = []
            seen_siblings: Set[NodeID] = set()
            for sibling_node, _relation in self.graph.get_move_candidates(
                parent_node, max_count=self.MOVE_MAX_PER_NODE
            ):
                if sibling_node in seen_siblings:
                    continue
                if sibling_node == state.current_node:
                    continue
                if sibling_node == parent_node:
                    continue
                if not state.can_move_to(sibling_node):
                    continue
                seen_siblings.add(sibling_node)
                siblings.append(sibling_node)

            if siblings:
                for sibling_node in siblings:
                    relevant_visits[str(sibling_node)] = self.global_node_visits.get(str(sibling_node), 0)
                    possible_actions.append(Action(
                        exploration_action=ActionType.BACKTRACK,
                        target_node=sibling_node
                    ))
            else:
                # No valid sibling: only backtrack to the parent
                possible_actions.append(Action(
                    exploration_action=ActionType.BACKTRACK,
                    target_node=parent_node
                ))
        
        if not possible_actions:
            return None, "CONTINUE"  # matching return type
        
        # **Key optimization**: pre-filter invalid actions and keep only valid options
        valid_actions = []
        for action in possible_actions:
            validation_error = self._validate_action(state, action)
            if validation_error is None:
                valid_actions.append(action)
            # Invalid ones are dropped and never shown to the LLM
        
        if not valid_actions:
            # All actions invalid: return the default
            print(f"  [Warning] No valid actions available at {state.current_node}", flush=True)
            return None, "CONTINUE"
        
        # Use the filtered valid actions
        possible_actions = valid_actions
        
        # Policy Cache & Decision Logic
        # Cache key includes path info, so reaching the same state via different paths gives different policies
        policy_key = self._get_policy_cache_key(state)
        data = None

        # Retry (with error_feedback): skip the cache and call the LLM again; otherwise the
        # same stale candidates would be hit and the same invalid action retried until MAX_RETRIES.
        skip_cache = error_feedback is not None

        # 1. Check Policy Cache
        if (not skip_cache) and policy_key in self.policy_cache:
            if not hasattr(self, '_policy_cache_hits'):
                self._policy_cache_hits = 0
                self._policy_cache_total = 0
            self._policy_cache_hits += 1
            self._policy_cache_total += 1
            hit_rate = self._policy_cache_hits / self._policy_cache_total * 100
            print(f"    [Policy Cache Hit] Reusing policy for {policy_key} (Hit rate: {hit_rate:.1f}%)", flush=True)
            data = self.policy_cache[policy_key]

        # 2. Call LLM (if not in cache and not Mock)
        elif self.rollout_simulator.policy_llm.__class__.__name__ != "MockLLM":
            if not hasattr(self, '_policy_cache_total'):
                self._policy_cache_hits = 0
                self._policy_cache_total = 0
            self._policy_cache_total += 1
            hit_rate = (self._policy_cache_hits / self._policy_cache_total * 100) if self._policy_cache_total > 0 else 0
            print(f"    [Policy Cache Miss] Calling LLM for {policy_key} (Hit rate: {hit_rate:.1f}%)", flush=True)
            try:
                # 1. Extract the subgraph and delta info
                policy_input = self.rollout_simulator._build_policy_input(state)
                if policy_input is None:
                    raise ValueError("Failed to build policy input")
                # 2. Inject visit frequencies of the MOVE / JUMP targets listed in the prompt
                for target_node, _relation in policy_input.get("move_candidates") or []:
                    relevant_visits[str(target_node)] = self.global_node_visits.get(str(target_node), 0)
                jump_candidates = policy_input.get("jump_candidates") or {}
                for event_id in list(jump_candidates.get("backward") or []) + list(jump_candidates.get("forward") or []):
                    jump_target = NodeID(state.current_node.entity, event_id)
                    relevant_visits[str(jump_target)] = self.global_node_visits.get(str(jump_target), 0)
                policy_input["visit_counts"] = relevant_visits
                
                # 2.5. Use the cached dialogue plan (it is not regenerated during policy decisions).
                # Plans are only generated/updated at ASK time (see the update logic in the rollout loop);
                # here the most recent plan is looked up in planning_registry.
                if hasattr(state, 'dialogue') and state.dialogue:
                    # Try to get the most recent plan from the cache,
                    # using the dialogue history as part of the key
                    event_ids = sorted([node.event_id for node in state.forward_stack])
                    dialogue_str = str(state.dialogue)
                    plan_key = f"Events:{event_ids}_Dialogue:{dialogue_str}"
                    
                    if plan_key in self.planning_registry:
                        dialogue_plan = self.planning_registry[plan_key]
                        if dialogue_plan:
                            policy_input["dialogue_plan"] = dialogue_plan
                            # print(f"    [Plan Reuse] Using cached plan from last ASK", flush=True)
                # No dialogue history yet means no ASK so far, so no plan is needed
                
                # 3. Build the prompt and call the LLM
                prompt = self.rollout_simulator.policy_prompt_builder.build_prompt(
                    **policy_input,
                    max_dialogue_context=3,
                    ask_marks=ask_marks,  # pass ASK mark positions
                    error_feedback=error_feedback,  # pass error feedback
                    video_summary=self.video_summary  # use directly; guaranteed non-None
                )
                messages = [{"role": "system", "content": self.rollout_simulator.policy_prompt_builder.system_prompt},
                            {"role": "user", "content": prompt}]
                
                response = self.rollout_simulator.policy_llm.call(
                    messages, 
                    enable_thinking=False  # disable thinking mode for action decisions
                )
                
                # 4. Parse the result
                import re
                json_match = re.search(r'\{[\s\S]*\}', response)
                if json_match:
                    data = json.loads(json_match.group())
                    # Store in cache (keyed by policy_key)
                    self.policy_cache[policy_key] = data
                    
            except Exception as e:
                print(f"  [Warning] Policy LLM decision failed: {e}, falling back to random")
        
        # 3. Process Data (from Cache or LLM)
        if data:
            actions_data = data.get("top_k_actions", [])
            
            if not actions_data and "exploration_action" in data:
                # Support the single-action format
                actions_data = [data]
            
            result_actions = []
            for act_data in actions_data[:5]: # take at most the top 5
                exp_type_str = act_data.get("exploration_action", "MOVE")
                if exp_type_str == "MOVE": exp_type = ActionType.MOVE
                elif exp_type_str == "JUMP": exp_type = ActionType.JUMP
                elif exp_type_str == "BACKTRACK": exp_type = ActionType.BACKTRACK
                else: exp_type = ActionType.MOVE

                target_str = str(act_data.get("action_target", "")).strip()
                target_node = self._match_action_target(target_str, exp_type, possible_actions)

                if target_node:
                    action_obj = Action(
                        exploration_action=exp_type,
                        target_node=target_node,
                        reasoning="", # reasoning disabled
                        action_score=float(act_data.get("action_score", 0.0))
                    )
                    result_actions.append(action_obj)
            
            if result_actions:
                # Decide whether to ask here (using the suggestion of the first action)
                dial_type_str = actions_data[0].get("dialogue_action", "CONTINUE")
                return result_actions, dial_type_str
        
        # Default random behavior (fallback)
        action = random.choice(possible_actions)
        
        # ASK decision:
        total_projected_asks = state.ask_count + len(ask_marks)
        if total_projected_asks < 3:
            default_dial = "ASK"
        else:
            default_dial = "ASK" if (state.step_count % 3 == 0) else "CONTINUE"
            
        return [action], default_dial
    
    def _generate_qa_at_mark(
        self,
        node_id: NodeID,
        ask_time: float,
        dialogue_history: List[Tuple[str, str]],
        planned_topic: str = "",
        previous_events: List[Dict] = None,
        dialogue_plan: Optional[Dict] = None
    ) -> Tuple[str, str, List[str]]:
        """
        Generate one Q&A turn via the LLM at a marked step (no caching; handled by the caller).
        
        Args:
            previous_events: previously visited events [{'event_id': int, 'summary': str, 'time': float}]
            dialogue_plan: dialogue plan {'optimal_length': int, 'overall_narrative': str}
        """
        # Get the current event and entity info
        current_entity = node_id.entity
        current_event_id = node_id.event_id
        
        # Get event details
        current_event = self.graph.events.get(current_event_id)
        
        # Build the scene description (full description of the current event, untruncated)
        scene_description = ""
        if current_event:
            if current_event.description:
                scene_description = current_event.description  # untruncated
            elif current_event.summary:
                scene_description = current_event.summary
            elif current_event.title:
                scene_description = current_event.title
            else:
                scene_description = f"A scene involving {current_entity}"
        
        # Build the background of previous events (full summary + key facts)
        previous_context = ""
        if previous_events:
            prev_info = []
            for evt in previous_events:
                if evt['event_id'] != current_event_id:
                    # Full summary
                    summary = evt.get('summary', '')
                    if summary:
                        prev_info.append(f"- Event: {summary}")
                    # Key facts of this event
                    prev_event = self.graph.events.get(evt['event_id'])
                    if prev_event:
                        for triple in prev_event.triples[:5]:  # 5 facts per event
                            relation = triple.relation.replace('_', ' ')
                            prev_info.append(f"  • {triple.subject} {relation} {triple.object}")
            if prev_info:
                previous_context = "**Previously explored events and facts:**\n" + "\n".join(prev_info)
        
        # Collect all facts of the current event related to the current entity (no limit)
        event_facts = []
        if current_event:
            for triple in current_event.triples:  # iterate over all triples
                if triple.subject == current_entity or triple.object == current_entity:
                    relation = triple.relation.replace('_', ' ')
                    fact_str = f"{triple.subject} {relation} {triple.object}"
                    event_facts.append(fact_str)
        
        # Use all facts related to the current entity (no limit)
        facts_text = "\n".join([f"- {f}" for f in event_facts]) if event_facts else "No specific facts available."
        
        # Build the dialogue history (the whole dialogue)
        dialogue_context = ""
        if dialogue_history:
            dialogue_context = "**Previous Dialogue (continue from here):**\n"
            for i, (q, a) in enumerate(dialogue_history):  # show the whole dialogue history
                dialogue_context += f"Turn {i+1}: Q: {q}\n         A: {a}\n"
        
        # Build plan guidance
        plan_str = ""
        if dialogue_plan:
            optimal_length = dialogue_plan.get('optimal_length', 10)
            narrative = dialogue_plan.get('overall_narrative', '')
            current_turn = len(dialogue_history) + 1  # index of the turn about to be generated
            remaining = optimal_length - len(dialogue_history)
            
            plan_str = f"\n**⭐ Dialogue Plan - MANDATORY GUIDANCE ⭐**\n"
            plan_str += f"- **Progress:** Generating Turn {current_turn} of {optimal_length} (target length)\n"
            plan_str += f"- **Remaining:** {remaining} turns left (including this one)\n"
            
            if narrative:
                plan_str += f"- **Narrative Direction:** {narrative}\n"
            
            if current_turn == optimal_length:
                plan_str += f"- **⚠️ CRITICAL:** This is the FINAL turn. Make it a strong, conclusive question that wraps up the dialogue.\n"
            elif remaining <= 2:
                plan_str += f"- **⚠️ IMPORTANT:** Only {remaining} turns left. Start moving toward conclusion.\n"
            else:
                plan_str += f"- **Pacing:** Distribute content evenly across remaining {remaining} turns. Don't rush or over-explain.\n"
            
            plan_str += "\n**Your question MUST align with the narrative plan and appropriate pacing.**\n"
        elif planned_topic:
            plan_str = f"\n**Dialogue Planning Direction:**\n{planned_topic}\n"
        
        prompt = f"""You are generating a video understanding dialogue. Generate the next natural Q&A pair.
{plan_str}

**Quality Requirements (How your output will be scored 0-5 for each):**
- **Naturalness**: Use fluent, conversational language (NO "Event", "ID", timestamps)
- **Informativeness**: Provide meaningful, specific details about the video
- **Coherence**: Each turn should logically follow from the previous ones
  - **Reference previous turns when appropriate**: Use phrases like "Following up on...", "After that...", "Building on the earlier question about..."
  - **Create narrative flow**: Connect new information to what was already discussed
- **Interactivity**: Questions should guide the viewer deeper into understanding
- **Diversity**: Vary question types and topics (don't repeat what was already discussed)
  - ⚠️ **CRITICAL: DO NOT ask questions that are semantically similar to previous questions**
  - Each question MUST explore NEW information or provide a DIFFERENT perspective
  - Before generating, check: "Is this question substantially different from all previous questions?"
- **Question Quality**: Ask clear, relevant, and thought-provoking questions

{previous_context}

**Current Scene (detailed):**
{scene_description}

**Available Facts:**
{facts_text}

{dialogue_context}

**Quality Requirements (STRICT EVALUATION STANDARDS):**

1. **Mainline Alignment**: Questions MUST focus on CRITICAL turning points in the main storyline. Avoid random side details.
2. **Deep Follow-up (Coherence)**: Questions should NATURALLY build on SPECIFIC details from previous answers.
3. **Objective Substance (NO Speculation)**: 
   - Answers MUST contain CONCRETE, VERIFIABLE details (names, locations, actions).
   - **FORBIDDEN**: Subjective feelings ("he felt sad"), atmosphere descriptions ("it was tense"), or generic fluff ("players performed well").
   - Every statement must be visually observable.
4. **Gate Compliance**:
   - **NO Future Info**: Do not ask about events that haven't happened yet (relative to current timestamp).
   - **NO Common Sense**: Answer must come from VIDEO FACTS, not general knowledge.

**Difficulty Mix (required for good benchmark):**
Your questions should span different difficulty levels:
- **Easy** (~30%): Direct observation (What color? Who is visible? Where is X?)
- **Medium** (~50%): Action/description (What did X do? How did Y react?)
- **Hard** (~20%): Reasoning/analysis (Why did X happen? How does A compare to B?)

**Question Type Diversity:**
Include variety across the dialogue:
- **Temporal**: "What happened before/after X?"
- **Comparison**: "How did France's defense differ from earlier?"
- **Causality**: "Why did Argentina choose this strategy?"
- **Counting**: "How many times did X occur in this sequence?"
- **Descriptive**: "What was X doing during this moment?"

**Instructions:**
- Generate a question that varies in type and difficulty
- Provide specific, factual answer based ONLY on available facts
- Build on previous turns when relevant (reference earlier facts)
- Ensure answer is directly verifiable from video (no guessing)

**Output JSON only:**
{{"question": "...", "answer": "..."}}"""
        
        # Call the Q&A generator LLM (thinking mode disabled)
        try:
            response = self.rollout_simulator.policy_llm.call(
                messages=[
                    {"role": "system", "content": "You are a professional video dialogue generator expert."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_new_tokens=8192,
                enable_thinking=False
            )
            
            # Parse JSON: greedy [\s\S]* supports nested braces / multi-line JSON
            # (a [^}]+ pattern would truncate nested structures such as {"a":{"b":1}})
            import re
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                qa_data = json.loads(json_match.group())
                question = qa_data.get('question', f"What can you tell me about {current_entity}?")
                answer = qa_data.get('answer', f"{current_entity} was actively involved in this scene.")
            else:
                # Fallback - use natural language
                question = f"What was {current_entity} doing in this scene?"
                answer = f"{current_entity} was involved in the action at this point in the video."
        
        except Exception as e:
            print(f"  [Warning] Q&A generation failed: {e}, using fallback")
            # Fallback - use natural language
            question = f"What was {current_entity} doing in this scene?"
            answer = f"{current_entity} was involved in the action at this point in the video."
        
        # Extract used_facts
        current_event = self.graph.events.get(current_event_id)
        used_facts = []
        if current_event:
            # Find triples related to the current entity
            relevant_triples = [
                t for t in current_event.triples
                if current_entity in [t.subject, t.object]
            ][:3]
            
            used_facts = [t.triple_id for t in relevant_triples if t.triple_id]
        
        return question, answer, used_facts
    
    def _generate_or_keep_plan(
        self,
        state: ExplorationState,
        trajectory: List[Dict],
        event_summaries: List[Dict],
        previous_plan: Optional[Dict] = None
    ) -> Dict:
        """
        Decide whether the plan needs updating; if so generate a new plan, otherwise keep the old one.
        A single LLM call performs both the decision and the generation.
        
        Args:
            state: current state
            trajectory: trajectory
            event_summaries: list of event summaries
            previous_plan: previous plan (if any)
        
        Returns:
            Plan dict (either newly generated or the previous plan)
        """
        import time
        t_start = time.time()
        
        # No previous_plan means this is the first time a plan is needed (even if state has inherited dialogue)
        if not previous_plan:
            return self._generate_dialogue_plan_internal(state, trajectory, event_summaries)
        
        # Build event context
        events_text_parts = []
        for e in event_summaries:
            evt = self.graph.get_event(e['event_id'])
            importance = getattr(evt, 'importance_score', 0.5) if evt else 0.5
            importance_label = f"[importance={importance:.2f}]"
            events_text_parts.append(
                f"- Event {e['event_id']} {importance_label}: {e['summary']}"
            )
        events_text = "\n".join(events_text_parts)
        
        # Recent dialogue
        recent_dialogue = ""
        if state.dialogue:
            recent_qa = state.dialogue[-1]
            recent_dialogue = f"Latest Q&A (just generated):\nQ: {recent_qa[0]}\nA: {recent_qa[1]}"
        
        previous_narrative = previous_plan.get('overall_narrative', '')
        previous_length = previous_plan.get('optimal_length', 10)
        current_turns = len(state.dialogue)
        
        video_summary = self.video_summary if self.video_summary else 'A sports video.'
        
        prompt = f"""You are monitoring a multi-turn Q&A dialogue about a video and deciding if the plan needs updating.

**Video Background:**
{video_summary}

**Events Being Explored:**
{events_text}

**PREVIOUS PLAN (made before latest Q&A):**
- Target Length: {previous_length} turns total
- Planned Direction: {previous_narrative}

**CURRENT STATUS (after latest Q&A):**
- Turns Completed: {current_turns} / {previous_length}
- {recent_dialogue}

**Your Decision Task:**
Evaluate if the plan should be kept or updated based on:
1. **Alignment**: Is the latest Q&A consistent with the planned direction?
2. **Coverage**: Did we explore what was intended, or did we deviate?
3. **Pacing**: Is the target length still appropriate given progress?
4. **New Information**: Did the latest Q&A reveal important aspects requiring plan adjustment?

**Response Options:**

Option A - Keep current plan (choose this if dialogue is on track):
{{"status": "NO_UPDATE"}}

Option B - Update plan (choose only if clear need to adjust):
{{"status": "UPDATE", "optimal_length": <new_total_target>, "overall_narrative": "<revised plan: explain what should happen from now until conclusion, and why we need to adjust>"}}

**Decision Bias:** 
Prefer "NO_UPDATE" to maintain consistency. Only choose "UPDATE" if:
- Dialogue significantly deviated from plan
- Latest Q&A opened crucial new topic requiring different direction
- Target length clearly needs adjustment

**Output JSON only:**"""
        
        try:
            response = self.rollout_simulator.policy_llm.call(
                messages=[
                    {"role": "system", "content": "You manage dialogue plans. Output JSON only."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                do_sample=False,
                enable_thinking=False,
                max_new_tokens=8192
            )
            
            # Parse the response
            import json, re
            match = re.search(r'\{[\s\S]*\}', response)
            if match:
                result = json.loads(match.group())
                status = result.get('status', 'UPDATE').upper()
                
                elapsed = time.time() - t_start
                
                if status == 'NO_UPDATE':
                    print(f"    [Plan Decision] NO_UPDATE - keeping previous plan (took {elapsed:.2f}s)", flush=True)
                    return previous_plan
                else:
                    # UPDATE - use the new plan
                    new_plan = {
                        'optimal_length': result.get('optimal_length', previous_length),
                        'overall_narrative': result.get('overall_narrative', '')
                    }
                    print(f"    [Plan Decision] UPDATE - length={new_plan['optimal_length']}, narrative length={len(new_plan['overall_narrative'])} chars (took {elapsed:.2f}s)", flush=True)
                    print(f"    [New plan] {json.dumps(new_plan, ensure_ascii=False, indent=2)}", flush=True)
                    return new_plan
            else:
                # No JSON matched: conservatively keep the old plan instead of returning None (which would break .get upstream)
                print(f"    [Plan Decision] LLM response could not be parsed as JSON; keeping previous_plan", flush=True)
                return previous_plan
        except Exception as e:
            print(f"    [Plan Update Failed] {e}, keeping previous plan", flush=True)
            return previous_plan

        # Safety net (should not be reached, but no path may return None)
        return previous_plan
    
    def _generate_dialogue_plan_internal(
        self,
        state: ExplorationState,
        trajectory: List[Dict],
        event_summaries: List[Dict]
    ) -> Dict:
        """
        Generate the initial dialogue plan (internal; used the first time a plan is needed).
        
        Returns:
            {
                'optimal_length': 6,
                'overall_narrative': '...'
            }
        """
        import time
        t_start = time.time()
        
        # Build the cache key
        event_ids = sorted([e['event_id'] for e in event_summaries])
        dialogue_str = str(state.dialogue)
        plan_key = f"Events:{event_ids}_Dialogue:{dialogue_str}"
        
        # Build event context (including importance info)
        events_text_parts = []
        for e in event_summaries:
            evt = self.graph.get_event(e['event_id'])
            importance = getattr(evt, 'importance_score', 0.5) if evt else 0.5
            importance_label = f"[importance={importance:.2f}]"
            events_text_parts.append(
                f"- Event {e['event_id']} {importance_label} (at {e.get('time', e['event_id'])}s): {e['summary']}"
            )
        events_text = "\n".join(events_text_parts)
        
        # Build the inherited dialogue
        inherited_text = ""
        if state.dialogue:
            inherited_text = "**Existing dialogue (already generated):**\n" + "\n".join([
                f"Turn {i+1}: Q: {q}\n         A: {a}"
                for i, (q, a) in enumerate(state.dialogue[:3])
            ])
        
        # Give suggestions based on the number and complexity of events
        num_events = len(event_summaries)
        if num_events <= 2:
            length_guidance = "3-5 turns (few events, keep it focused)"
        elif num_events <= 4:
            length_guidance = "5-7 turns (moderate content coverage)"
        else:
            length_guidance = "7-10 turns (rich content to explore)"
        
        # Get the video summary (guaranteed to be initialized in __init__)
        video_summary = self.video_summary if self.video_summary else 'A sports video.'
        
        prompt = f"""You are creating an **INITIAL PLAN** for a multi-turn Q&A dialogue about a video.

**Video Background:**
{video_summary}
        
**Video Events Covered:**
{events_text}

{inherited_text if inherited_text else "**Note:** This is the very first plan - no dialogue exists yet."}

**Your Task:**
Create a comprehensive plan for the upcoming dialogue that will:
- Guide exploration to cover important events
- Ensure coherent, focused questions about key moments
- Maximize coverage of critical mainline moments

**Instructions:**
1. **Analyze Event Importance**: 
   - Events with importance ≥ 0.7 are **critical mainline moments** (must cover)
   - Events with 0.5-0.7 are **supporting moments** (cover if relevant)
   - Events < 0.5 are **minor details** (skip unless essential for context)
   
2. **Decide Target Length**: 
   Based on event coverage needs. Guidance: {length_guidance}
   {"- Include existing " + str(len(state.dialogue)) + " turns in your count" if state.dialogue else "- Start from 0 turns"}
   
3. **Create Narrative Plan**:
   {"- Note what has been discussed so far" if state.dialogue else "- This is the starting point"}
   - Describe the conversation flow: what topics to explore in what order
   - Prioritize high-importance events (0.7+) in your plan
   - Explain the reasoning for this structure
   - Suggest a natural conclusion

**Output JSON only:**
{{"optimal_length": <total_target_turns>, "overall_narrative": "<Describe the full conversation arc from {'current point' if state.dialogue else 'beginning'} to end, explaining which key events to cover and why>"}}"""
        
        try:
            response = self.rollout_simulator.policy_llm.call(
                messages=[
                    {"role": "system", "content": "You plan dialogues. Output JSON only."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                do_sample=False,
                enable_thinking=False,
                max_new_tokens=8192
            )
            
            # Parse JSON
            import json, re
            match = re.search(r'\{[\s\S]*\}', response)
            if match:
                plan = json.loads(match.group())
                elapsed = time.time() - t_start
                narrative = plan.get('overall_narrative', '')
                print(f"  [Dialogue plan] length={plan.get('optimal_length', 'N/A')}, narrative length={len(narrative)} chars (took {elapsed:.2f}s)", flush=True)
                # Print the full plan JSON
                import json
                print(f"  [Plan JSON] {json.dumps(plan, ensure_ascii=False, indent=2)}", flush=True)
                
                # Write to cache
                self.planning_registry[plan_key] = plan
                return plan
        except Exception as e:
            print(f"  [Planning failed] {e}, using fallback plan", flush=True)
        
        # Fallback plan
        fallback_length = min(6, max(4, len(state.dialogue) + 4))
        fallback_plan = {
            'optimal_length': fallback_length,
            'overall_narrative': "Continue the dialogue naturally based on the events."
        }
        # Write to cache (fallbacks are cached too, to avoid repeated failures)
        self.planning_registry[plan_key] = fallback_plan
        return fallback_plan

    def _evaluate_with_judge(
        self,
        final_state: ExplorationState,
        trajectory: List[Dict],
        is_from_root: bool
    ) -> float:
        """
        Evaluate dialogue quality with the judge (full 8 dimensions, 4 groups).
        
        Returns:
            Normalized reward in [0, 1]
        """
        # Use judge_evaluator if available
        if self.judge_evaluator:
            # Score details are already printed in judge_evaluator.evaluate; no need to repeat
            result = self.judge_evaluator.evaluate(final_state, trajectory, is_from_root)
            reward = result.get('reward_normalized', 0.0)
            gates = result.get('gates') or {}
            # Valid = all validity gates pass (J_qual is set to 0 when a gate fails)
            self.last_judge_valid = bool(gates) and all(g.get('pass') for g in gates.values())
            return reward
        else:
            # Fall back to heuristic scoring
            reward = self._heuristic_reward(final_state, trajectory, is_from_root)
            self.last_judge_valid = reward > 0
            return reward

    def _set_last_reward_components(
        self,
        judge_reward: float,
        weighted_reward: float,
        time_coverage: Dict,
    ) -> None:
        """Cache the reward components of the latest simulation for logging and debugging."""
        self.last_judge_reward = judge_reward
        self.last_time_coverage = time_coverage
        self.last_weighted_reward = weighted_reward
        if not time_coverage and weighted_reward == 0.0:
            # Branch with no dialogue to evaluate
            self.last_judge_valid = False

    def _apply_time_coverage_reward(
        self,
        judge_reward: float,
        final_state: ExplorationState,
    ) -> float:
        """Weight time coverage into the reward and use the result as the MCTS backprop score.

        This uses the same formula as ``combined_score`` at save time:
        ``0.7 * judge_reward + 0.3 * time_coverage_score``.
        """
        coverage = compute_time_coverage(
            getattr(final_state, "ask_times", []) or [],
            self.video_duration,
        )
        weighted_reward = compute_combined_score(
            reward_normalized=judge_reward,
            coverage_score=coverage.get("score"),
        )
        self._set_last_reward_components(judge_reward, weighted_reward, coverage)
        return weighted_reward

    def _effective_ask_time_after_action(
        self,
        state: ExplorationState,
        action: Optional[Action],
    ) -> float:
        """Return the semantic time point that ASK should record after executing the action."""
        ask_time = float(state.t_seen)
        if action is not None and action.target_node is not None:
            event = self.graph.events.get(action.target_node.event_id)
            if event is not None:
                ask_time = max(ask_time, float(event.end))
        return ask_time

    def _count_asks_at_time(self, state: ExplorationState, ask_time_value: float) -> int:
        """Count how many ASK turns already happened at a given observed time point."""
        ask_time_value = float(ask_time_value)
        count = 0
        for ask_time in getattr(state, "ask_times", []) or []:
            try:
                if abs(float(ask_time) - ask_time_value) <= 1e-6:
                    count += 1
            except (TypeError, ValueError):
                continue
        return count
    
    def _heuristic_reward(
        self,
        final_state: ExplorationState,
        trajectory: List[Dict],
        is_from_root: bool
    ) -> float:
        """
        Heuristic reward (used when there is no judge_evaluator).
        """
        # Simplified gate check
        if len(final_state.dialogue) < 3:
            return 0.0
        
        has_facts = all(len(facts) > 0 for facts in final_state.used_facts)
        if not has_facts:
            return 0.0
        
        # Simplified scoring
        s1 = min(5, len(final_state.dialogue))
        s2 = 4 if is_from_root else 3
        s3 = min(5, len(final_state.dialogue))
        s4 = min(5, len(final_state.dialogue))
        s5 = min(5, len(final_state.facts_exposed) // 3)
        
        # S6: breadth computed from the trajectory
        visited_events = set()
        for step in trajectory:
            if 'state_after' in step:
                visited_events.add(step['state_after'].current_event)
        s6 = min(5, len(visited_events))
        
        s7 = min(5, len(final_state.dialogue))
        s8 = min(5, len(final_state.dialogue))
        
        R = 2 * (s1 + s2 + s3) + (s4 + s5 + s6 + s7 + s8)
        R_norm = R / 55.0
        
        print(f"  [Heuristic] S1={s1}, S2={s2}, S3={s3}, S4={s4}, S5={s5}, S6={s6}, S7={s7}, S8={s8}")
        print(f"  [Heuristic] Total: {R}/55 → {R_norm:.3f}")
        
        return R_norm
    
    def _is_terminal_state(self, state: ExplorationState) -> bool:
        """Whether this is a terminal state (thresholds come from MCTSConfig)."""
        cfg = self.config
        return (
            state.step_count >= cfg.max_step_count
            or state.ask_count >= cfg.max_ask_count
            or state.continuous_no_ask >= cfg.max_continuous_no_ask
        )
    
    # Backpropagation uses _backpropagate_path (based on the actual search path);
    # a parent-pointer-based version would be ambiguous in the DAG structure.

    def _backpropagate_path(self, path: List[MCTSNode], reward: float, is_root_path: bool):
        """
        Backpropagate the reward along the actual search path.
        
        Uses the recorded actual search path instead of the node's parent pointers,
        so cross-tree connections are handled correctly.
        
        Args:
            path: full search path from the root to the leaf
            reward: reward value
            is_root_path: whether the path starts from a real root
        """
        print(f"\n  [Backpropagation] Propagating reward {reward:.4f} along search path (root_path={is_root_path})")
        
        # Update backwards along the actual search path
        for i, node in enumerate(reversed(path)):
            node.update(reward, is_root_path)
            # Record updates of key nodes
            if node.is_root or i < 3:
                node_name = f"Root:{node.state.current_node.entity}" if node.is_root else str(node.state.current_node)
                print(f"    - Updating {node_name}: Visits={node.visits}, AvgReward={node.total_reward/node.visits:.4f}")
    
    
    # DEPRECATED: the methods below are obsolete under the DAG structure
    # def _get_path_from_root(self, node: MCTSNode) -> List[MCTSNode]:
    #     """Get the path from the root to the current node - deprecated; paths are not unique in a DAG"""
    #     path = []
    #     current = node
    #     while current is not None:
    #         path.append(current)
    #         current = current.parents[0] if current.parents else None
    #     return list(reversed(path))
    # 
    # def _get_root_of_node(self, node: MCTSNode) -> MCTSNode:
    #     """Get the root of a node - deprecated; a node can have several roots in a DAG"""
    #     current = node
    #     while current.parents:
    #         current = current.parents[0]
    #     return current
    
    def _get_node_key(self, state: ExplorationState) -> str:
        """
        Search-node identifier = (entity, event).
        Path/dialogue-related state is stored in PathState and not encoded in the node identifier.
        """
        return f"{state.current_node.entity}_{state.current_node.event_id}"

    def _get_qa_cache_key(self, state: ExplorationState) -> str:
        """
        Build the QA cache key from position, background and observation time.
        Key = {entity}_{event_id}_{dialogue_hash}_{t_seen}
        """
        dialogue_str = "".join([q + a for q, a in state.dialogue])
        dialogue_hash = hashlib.md5(dialogue_str.encode()).hexdigest()[:8]
        
        return f"{state.current_node.entity}_{state.current_node.event_id}_{dialogue_hash}_{state.t_seen:.1f}"
    
    def _get_policy_cache_key(self, state: ExplorationState) -> str:
        """
        Build the policy cache key from position, dialogue history and visited path.
        Key = {entity}_{event_id}_{dialogue_hash}_{path_hash}
        
        Note: the policy decision depends on the visited path, because the best next action
        may differ when the same state is reached via different paths.
        """
        # Dialogue hash
        dialogue_str = "".join([q + a for q, a in state.dialogue])
        dialogue_hash = hashlib.md5(dialogue_str.encode()).hexdigest()[:8]
        
        # Path hash (sequence of visited nodes)
        path_str = "|".join([str(node) for node in state.forward_stack])
        path_hash = hashlib.md5(path_str.encode()).hexdigest()[:8]
        
        return f"{state.current_node.entity}_{state.current_node.event_id}_{dialogue_hash}_{path_hash}"
    
    def _get_rollout_cache_key(self, full_path: List[MCTSNode], is_from_root: bool) -> str:
        """Build the rollout cache key (deprecated, structure kept)."""
        path_str = "|".join([
            f"{n.state.current_node.entity}_{n.state.current_node.event_id}"
            for n in full_path
        ])
        path_str += f"|root={is_from_root}"
        
        return hashlib.md5(path_str.encode()).hexdigest()[:12]
    
    def _print_stats(self):
        """Print statistics."""
        total_visits = sum(r.visits for r in self.roots)
        print(f"  Total visits: {total_visits}")
        print(f"  Simulations: {self.total_simulations}")
        print(f"  Cache hits: {self.cache_hits}")
        print(f"  Active roots: {len(self.roots)}")
        
        for i, root in enumerate(self.roots):
            avg_reward = root.total_reward / root.visits if root.visits > 0 else 0
            print(f"    Root {i+1} ({root.state.current_node.entity}): "
                  f"visits={root.visits}, avg_reward={avg_reward:.3f}")
    
    def _print_final_stats(self):
        """Print final statistics."""
        print(f"Total simulations: {self.total_simulations}")
        print(f"Policy cache size: {len(self.policy_cache)}")
        print(f"State QA registry size: {len(self.state_qa_registry)}")
        print(f"Final roots: {len(self.roots)}")
        print(f"Node registry size: {len(self.node_registry)}")
        
        print("\nBest root:")
        best_root = max(self.roots, key=lambda r: r.visits)
        avg_reward = best_root.total_reward / best_root.visits if best_root.visits > 0 else 0
        print(f"  Entity: {best_root.state.current_node.entity}")
        print(f"  Visits: {best_root.visits}")
        print(f"  Avg reward: {avg_reward:.3f}")
    
    def get_best_dialogue(self) -> List[Tuple[str, str]]:
        """Get the best dialogue."""
        if not self.roots:
            return []
        
        # Find the most visited root
        best_root = max(self.roots, key=lambda r: r.visits)
        
        # Follow the most-visited path to a leaf
        current = best_root
        visited = {id(best_root)}
        max_depth = 200
        depth = 0
        while current.children and depth < max_depth:
            next_child = current.most_visited_child()
            if id(next_child) in visited:
                print(f"  ⚠️ WARNING: Cycle detected in get_best_dialogue, breaking")
                break
            visited.add(id(next_child))
            current = next_child
            depth += 1
        
        return current.state.dialogue


# Import the math module
import math


if __name__ == "__main__":
    print("MCTS Tree V2 - Refactored Version")
    print("Run tests in test_mcts_v2.py")
