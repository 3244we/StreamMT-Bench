"""
Data loader: loads the video event graph from JSON files.

Data structures and implementation mapping (design doc Ch. 11).
"""

import json
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict

from data_structures import (
    NodeID, Triple, Event, CoreEntity,
    EntityType
)


class VideoEventGraph:
    """
    Video event graph: wraps all data and the query interface.
    """
    
    def __init__(self):
        self.events: Dict[int, Event] = {}  # event_id -> Event
        self.core_entities: Dict[str, CoreEntity] = {}  # entity_name -> CoreEntity
        self.entity_bank: Dict[str, Dict[str, int]] = {}  # entity alias mapping
        
        # core mappings (design doc Sec. 1.2)
        self.core_map: Dict[str, Dict[int, NodeID]] = defaultdict(dict)
        self.core_events: Dict[str, List[int]] = defaultdict(list)
        
        # global statistics
        self.total_events: int = 0
        self.total_entities: int = 0
        self.total_triples: int = 0
        
        # video summary and event descriptions (used by the judge)
        self.overall_narrative: str = ""  # overall video summary
        self.event_descriptions: Dict[int, Dict[str, str]] = {}  # event_id -> {summary, detailed_description}
    
    @classmethod
    def load_from_directory(cls, data_dir: str, 
                           min_core_entities: int = 20,
                           top_k_percent: float = 0.5) -> 'VideoEventGraph':
        """
        Load all data from a directory.
        
        Args:
            data_dir: data directory (contains key_triples.json etc.)
            min_core_entities: minimum number of core entities (default 20)
            top_k_percent: or the top-k% by importance (default 50%)
        
        Returns:
            a VideoEventGraph instance
        """
        graph = cls()
        data_path = Path(data_dir)
        
        print(f"Loading data from: {data_path}")
        
        # 1. Load triples
        triples_file = data_path / "key_triples.json"
        if not triples_file.exists():
            raise FileNotFoundError(f"File not found: {triples_file}")
        
        with open(triples_file, 'r', encoding='utf-8') as f:
            triples_data = json.load(f)
        
        print(f"Loading {len(triples_data['events'])} events...")
        for event_data in triples_data['events']:
            event = graph._parse_event(event_data)
            graph.events[event.event_id] = event
            graph.total_triples += len(event.triples)
        
        graph.total_events = len(graph.events)
        print(f"  - Total events: {graph.total_events}")
        print(f"  - Total triples: {graph.total_triples}")
        
        # 2. Load core entities
        entities_file = data_path / "key_entities_cross_event.json"
        if entities_file.exists():
            with open(entities_file, 'r', encoding='utf-8') as f:
                entities_data = json.load(f)
            
            all_entities_data = entities_data['key_entities']
            print(f"Loading {len(all_entities_data)} candidate entities...")
            
            # Create all entity objects
            all_entities = []
            for entity_data in all_entities_data:
                entity = CoreEntity(
                    entity=entity_data['entity'],
                    importance_score=entity_data['importance_score'],
                    event_count=entity_data['event_count'],
                    events=[],  # filled in later from the triples
                    primary_type=entity_data['primary_type']
                )
                all_entities.append(entity)
            
            # Sort by importance
            all_entities.sort(key=lambda e: e.importance_score, reverse=True)
            
            # How many core entities to select
            top_k_count = max(int(len(all_entities) * top_k_percent), min_core_entities)
            top_k_count = min(top_k_count, len(all_entities))  # no more than the total
            
            # Select core entities
            selected_entities = all_entities[:top_k_count]
            
            for entity in selected_entities:
                graph.core_entities[entity.entity] = entity
            
            # Actual threshold
            actual_threshold = selected_entities[-1].importance_score if selected_entities else 0
            
            print(f"  - Core entities: {len(graph.core_entities)}")
            print(f"  - Selection: top {top_k_percent*100:.0f}% or at least {min_core_entities}")
            print(f"  - Actual threshold: importance_score >= {actual_threshold:.3f}")
        else:
            print(f"Warning: core entity file not found {entities_file}")
        
        # 3. Load the entity alias bank
        entity_bank_file = data_path / "entity_bank.json"
        if entity_bank_file.exists():
            with open(entity_bank_file, 'r', encoding='utf-8') as f:
                graph.entity_bank = json.load(f)
            print(f"Loaded entity alias bank: {len(graph.entity_bank)} entities")
        
        # 4. Build core_map and core_events (design doc Sec. 11.4)
        print("Building core entity mappings...")
        graph._build_core_mappings()
        
        # 5. Generate event descriptions
        print("Generating event descriptions...")
        for event in graph.events.values():
            event.generate_description(max_tokens=500)
        
        print("Data loading complete!")
        print(f"Core entity details:")
        for entity_name, core_entity in sorted(
            graph.core_entities.items(), 
            key=lambda x: x[1].importance_score, 
            reverse=True
        )[:10]:
            event_count = len(graph.core_events.get(entity_name, []))
            print(f"  - {entity_name}: importance={core_entity.importance_score:.3f}, "
                  f"num_events={event_count}")
        
        return graph
    
    def _parse_event(self, event_data: dict) -> Event:
        """Parse a single event record."""
        triples = []
        for triple_data in event_data.get('triples', []):
            triple = Triple(
                subject=triple_data['subject'],
                relation=triple_data['relation'],
                object=triple_data['object'],
                subject_type=triple_data['subject_type'],
                object_type=triple_data['object_type'],
                level=triple_data.get('level', 'local'),
                chunk_id=triple_data.get('chunk_id', ''),
                original_subject=triple_data.get('original_subject', ''),
                original_relation=triple_data.get('original_relation', ''),
                original_object=triple_data.get('original_object', '')
            )
            triples.append(triple)
        
        event = Event(
            event_id=event_data['event_id'],
            title=event_data['title'],
            start=event_data['start'],
            end=event_data['end'],
            triples=triples,
            description=event_data.get('description', ''),
            summary=event_data.get('summary', '')
        )
        
        return event
    
    def _build_core_mappings(self):
        """
        Build core_map and core_events by scanning the triples of every event
        and recording where core entities occur.
        """
        for event_id, event in self.events.items():
            entities_in_event = set()
            
            # Collect all entities in this event
            for triple in event.triples:
                entities_in_event.add(triple.subject)
                entities_in_event.add(triple.object)
            
            # Create node mappings for core entities
            for entity in entities_in_event:
                if entity in self.core_entities:
                    node = NodeID(entity, event_id)
                    self.core_map[entity][event_id] = node
                    
                    # Record the event
                    if event_id not in self.core_events[entity]:
                        self.core_events[entity].append(event_id)
        
        # Sort the event lists
        for entity in self.core_events:
            self.core_events[entity].sort()
            # Update CoreEntity.events
            if entity in self.core_entities:
                self.core_entities[entity].events = self.core_events[entity]
    
    def get_event(self, event_id: int) -> Optional[Event]:
        """Return the given event."""
        return self.events.get(event_id)
    
    def is_core_entity(self, entity: str) -> bool:
        """Whether the entity is a core entity."""
        return entity in self.core_entities
    
    def get_node(self, entity: str, event_id: int) -> Optional[NodeID]:
        """Return the node of the given entity in the given event."""
        return self.core_map.get(entity, {}).get(event_id)
    
    def get_entity_events(self, entity: str) -> List[int]:
        """Return all events in which the entity appears."""
        if entity in self.core_events:
            return self.core_events[entity]
        
        # Not a core entity: look it up on the fly
        events = []
        for event_id, event in self.events.items():
            if entity in event.get_entities():
                events.append(event_id)
        return sorted(events)
    
    def get_jump_candidates(self, entity: str, current_event: int) -> Dict[str, List[int]]:
        """
        Return JUMP candidate events (naming matches mcts_tree_v2._jump_event_window:
        backward = past (e2 < e), forward = future (e2 > e)).

        Design doc Sec. 2.1:
        - backward: e2 < e and e - e2 <= 5 (into the past, limited to 5 events)
        - forward : e2 > e, keeping only the nearest N to bound the candidate count

        Returns:
            {"backward": [...], "forward": [...]}
            backward is in reverse time order (most recent first), forward in time order (earliest first)
        """
        if not self.is_core_entity(entity):
            return {"backward": [], "forward": []}
        
        all_events = self.core_events[entity]
        backward = []
        forward = []
        
        for e2 in all_events:
            if e2 < current_event and current_event - e2 <= 5:
                backward.append(e2)
            elif e2 > current_event:
                forward.append(e2)
        
        # forward sampling: nearest 10 future events (matches mcts_tree_v2.JUMP_FORWARD_MAX_COUNT)
        forward_sampled = self._sample_forward_events(forward, current_event, max_count=10)
        
        return {
            "backward": sorted(backward, reverse=True),  # most recent first
            "forward": forward_sampled
        }
    
    def _sample_forward_events(self, forward_events: List[int],
                               current_event: int, max_count: int = 10) -> List[int]:
        """
        Sample forward (future) JUMP candidate events.

        Strategy: from ``forward_events`` (events of this entity with e > current_event),
        take the ``max_count`` with the **smallest event ids**, i.e. the next N events in
        which the entity appears (not necessarily +1, +2, ...; depends on where it appears).
        """
        if not forward_events:
            return []
        return sorted(forward_events)[:max_count]
    
    def get_move_candidates(self, node: NodeID, max_count: int = 15) -> List[Tuple[NodeID, str]]:
        """
        Return MOVE candidates: adjacent nodes within the current event.
        
        Returns:
            List of (target_node, relation)
        """
        event = self.get_event(node.event_id)
        if not event:
            return []
        
        candidates = []
        entity = node.entity
        
        # Find triples involving the current entity
        for triple in event.triples:
            target_entity = None
            relation = triple.relation
            
            if triple.subject == entity:
                target_entity = triple.object
            elif triple.object == entity:
                target_entity = triple.subject
                relation = f"<-{relation}"  # reverse relation
            
            if target_entity:
                target_node = NodeID(target_entity, node.event_id)
                candidates.append((target_node, relation, triple.level))
        
        # Sort by level priority and cap the count
        candidates.sort(key=lambda x: (
            x[2] != "global",  # global first
            x[1]  # then by relation name
        ))
        
        # Drop the level field on return
        return [(node, relation) for node, relation, level in candidates[:max_count]]


if __name__ == "__main__":
    # Loader smoke test. Usage: python data_loader.py <key_triples_dir>
    import sys
    
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        print("Usage: python data_loader.py <key_triples_dir>")
        sys.exit(1)
    
    print("="*60)
    print("Testing the data loader")
    print("="*60)
    
    graph = VideoEventGraph.load_from_directory(data_dir)
    
    print("\n" + "="*60)
    print("Testing queries")
    print("="*60)
    
    # Test event lookup
    event1 = graph.get_event(1)
    if event1:
        print(f"\nEvent 1: {event1.title}")
        print(f"  Time: {event1.start}s - {event1.end}s")
        print(f"  Triples: {len(event1.triples)}")
        print(f"  Entities: {len(event1.get_entities())}")
    
    # Test core entities
    if "Lionel Messi" in graph.core_entities:
        messi = graph.core_entities["Lionel Messi"]
        events = graph.get_entity_events("Lionel Messi")
        print(f"\nLionel Messi:")
        print(f"  Importance: {messi.importance_score:.3f}")
        print(f"  Num events: {len(events)}")
        print(f"  Events: {events[:10]}...")
        
        # Test JUMP candidates
        if events:
            current = events[5] if len(events) > 5 else events[0]
            candidates = graph.get_jump_candidates("Lionel Messi", current)
            print(f"\nJUMP candidates from event {current}:")
            print(f"  Backward: {candidates['backward']}")
            print(f"  Forward: {candidates['forward']}")
    
    # Test MOVE candidates
    node = NodeID("Argentina", 1)
    move_candidates = graph.get_move_candidates(node, max_count=10)
    print(f"\nMOVE candidates from node {node}:")
    for target, relation in move_candidates[:5]:
        print(f"  -> {target.entity} (via {relation})")

