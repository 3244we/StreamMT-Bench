"""
Subgraph extractor: extracts k-hop subgraphs used as Policy input.

Implements the k-hop subgraph extraction algorithm (design doc, Sec. 11.6).
"""

from typing import Dict, List, Set, Optional
from data_structures import NodeID, Triple, Event
from data_loader import VideoEventGraph


def estimate_tokens(text: str) -> int:
    """Rough token-count estimate (CJK ~1.5 chars/token, other text ~4 chars/token)."""
    # Simple estimate: CJK chars / 1.5 + other chars / 4
    chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    other_chars = len(text) - chinese_chars
    return int(chinese_chars / 1.5 + other_chars / 4)


def extract_k_hop_subgraph(
    graph: VideoEventGraph,
    node: NodeID,
    k: int = 2,
    max_triples: int = 30,
    max_tokens: int = 400
) -> dict:
    """
    Extract a k-hop subgraph.
    
    Args:
        graph: Video event graph
        node: Center node
        k: Number of hops (2 recommended)
        max_triples: Maximum number of triples to return
        max_tokens: Maximum token budget
    
    Returns:
        Subgraph dict with center, event, triples, etc.
    """
    event = graph.get_event(node.event_id)
    if not event:
        return {
            "center": str(node),
            "event": node.event_id,
            "triples": [],
            "hop_info": {"total_found": 0, "returned": 0}
        }
    
    entity = node.entity
    visited_entities = {entity}
    result_triples = []
    current_layer = {entity}
    
    # Record the hop at which each triple was found
    triple_hops: Dict[str, int] = {}
    
    # Expand layer by layer
    for hop in range(k):
        next_layer = set()
        
        for ent in current_layer:
            # Find triples involving this entity
            for triple in event.triples:
                add_triple = False
                new_entity = None
                
                if triple.subject == ent:
                    add_triple = True
                    new_entity = triple.object
                elif triple.object == ent:
                    add_triple = True
                    new_entity = triple.subject
                
                if add_triple:
                    # Record the triple and its hop level
                    if triple.triple_id not in triple_hops:
                        triple_hops[triple.triple_id] = hop + 1
                        result_triples.append(triple)
                    
                    # Add new entities to the next frontier
                    if new_entity and new_entity not in visited_entities:
                        next_layer.add(new_entity)
                        visited_entities.add(new_entity)
        
        current_layer = next_layer
        if not current_layer:
            break  # No new entities
    
    # Deduplicate (already deduplicated by triple_id above)
    unique_triples = []
    seen_ids = set()
    for triple in result_triples:
        if triple.triple_id not in seen_ids:
            unique_triples.append(triple)
            seen_ids.add(triple.triple_id)
    
    # Sort by priority:
    # 1. level="global" first
    # 2. fewer hops first (closer to the center)
    # 3. subject in lexicographic order
    unique_triples.sort(key=lambda t: (
        t.level != "global",
        triple_hops.get(t.triple_id, 99),
        t.subject
    ))
    
    # Limit count and token budget
    final_triples = []
    current_tokens = 0
    
    for triple in unique_triples:
        # Estimate this triple's token count
        triple_text = f"{triple.subject} {triple.relation} {triple.object}"
        triple_tokens = estimate_tokens(triple_text)
        
        if len(final_triples) >= max_triples:
            break
        if current_tokens + triple_tokens > max_tokens:
            break
        
        final_triples.append(triple)
        current_tokens += triple_tokens
    
    # Hop distribution statistics
    hop_distribution = {}
    for triple in final_triples:
        hop_num = triple_hops.get(triple.triple_id, 0)
        hop_distribution[hop_num] = hop_distribution.get(hop_num, 0) + 1
    
    return {
        "center": str(node),
        "event": node.event_id,
        "triples": [t.to_dict() for t in final_triples],
        "hop_info": {
            "total_found": len(unique_triples),
            "returned": len(final_triples),
            "estimated_tokens": current_tokens,
            "hop_distribution": hop_distribution
        }
    }


def format_subgraph_for_prompt(subgraph: dict, 
                               include_hop_info: bool = False) -> str:
    """
    Format a subgraph as prompt text.
    
    Args:
        subgraph: Return value of extract_k_hop_subgraph
        include_hop_info: Whether to include hop statistics
    
    Returns:
        Formatted text
    """
    # NOTE: these labels are inserted verbatim into the Policy prompt. They are
    # kept as the original Chinese labels (written as escapes) so the prompt is
    # byte-identical to the one used to build the benchmark:
    # "Center node: ", "Event: Event ", "Number of triples: ", "Triple list:".
    lines = [f"\u4e2d\u5fc3\u8282\u70b9: {subgraph['center']}"]
    lines.append(f"\u4e8b\u4ef6: Event {subgraph['event']}")
    lines.append(f"\u4e09\u5143\u7ec4\u6570: {len(subgraph['triples'])}")
    lines.append("")
    lines.append("\u4e09\u5143\u7ec4\u5217\u8868:")
    
    for i, triple in enumerate(subgraph['triples'], 1):
        level_mark = "★" if triple['level'] == "global" else "·"
        lines.append(
            f"  {level_mark} {triple['subject']} --[{triple['relation']}]--> {triple['object']}"
        )
    
    if include_hop_info:
        hop_info = subgraph['hop_info']
        lines.append("")
        lines.append(f"Stats: found {hop_info['total_found']}, "
                    f"returned {hop_info['returned']}, "
                    f"~{hop_info.get('estimated_tokens', 0)} tokens")
    
    return "\n".join(lines)


def compute_delta_facts(
    subgraph: dict,
    facts_exposed: Set[str]
) -> Dict[str, any]:
    """
    Compute newly available facts (delta).
    
    Design doc Sec. 6.4: signals new information to help the Policy decide whether to ASK.
    
    Args:
        subgraph: Current subgraph
        facts_exposed: Set of fact IDs already used
    
    Returns:
        Dict with delta information
    """
    current_facts = {t['triple_id'] for t in subgraph['triples']}
    delta = current_facts - facts_exposed
    
    # Representative facts from the delta (at most 5)
    delta_triples = [
        t for t in subgraph['triples']
        if t['triple_id'] in delta
    ]
    
    # Sort by level priority
    delta_triples.sort(key=lambda t: (t['level'] != "global", t['subject']))
    
    sample_facts = delta_triples[:5]
    
    return {
        "delta_size": len(delta),
        "current_facts_count": len(current_facts),
        "exposed_facts_count": len(facts_exposed),
        "sample_facts": [
            f"{t['subject']} {t['relation']} {t['object']}"
            for t in sample_facts
        ]
    }


if __name__ == "__main__":
    # Subgraph extraction smoke test.
    # Usage: python subgraph_extractor.py <event_graph_data_dir>
    import sys
    from data_loader import VideoEventGraph
    from data_structures import NodeID
    
    print("="*60)
    print("Testing subgraph extractor")
    print("="*60)
    
    # Load data
    if len(sys.argv) < 2:
        print("Usage: python subgraph_extractor.py <event_graph_data_dir>")
        sys.exit(1)
    data_dir = sys.argv[1]
    
    print("\nLoading data...")
    graph = VideoEventGraph.load_from_directory(data_dir)
    
    # Test: 2-hop subgraph centered at Argentina@E1
    print("\n" + "="*60)
    print("Test 1: 2-hop subgraph of Argentina@E1")
    print("="*60)
    
    node = NodeID("Argentina", 1)
    subgraph = extract_k_hop_subgraph(graph, node, k=2, max_triples=20)
    
    print(format_subgraph_for_prompt(subgraph, include_hop_info=True))
    
    # Test: Lionel Messi@E10
    print("\n" + "="*60)
    print("Test 2: 2-hop subgraph of Lionel Messi@E10")
    print("="*60)
    
    node2 = NodeID("Lionel Messi", 10)
    subgraph2 = extract_k_hop_subgraph(graph, node2, k=2, max_triples=20)
    
    print(format_subgraph_for_prompt(subgraph2, include_hop_info=True))
    
    # Test delta computation
    print("\n" + "="*60)
    print("Test 3: delta computation")
    print("="*60)
    
    # Assume some facts have already been used
    facts_exposed = {subgraph2['triples'][0]['triple_id']}
    delta_info = compute_delta_facts(subgraph2, facts_exposed)
    
    print(f"Delta size: {delta_info['delta_size']}")
    print(f"Current facts: {delta_info['current_facts_count']}")
    print(f"Used facts: {delta_info['exposed_facts_count']}")
    print(f"\nSample new facts:")
    for i, fact in enumerate(delta_info['sample_facts'], 1):
        print(f"  {i}. {fact}")



