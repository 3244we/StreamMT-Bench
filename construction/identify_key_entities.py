#!/usr/bin/env python3
"""
Key entity identification script.
Selects key entities along multiple dimensions: entity type, frequency, event coverage, etc.
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Set
import math


# Entity type definitions (consistent with the definitions used at extraction time)
ENTITY_TYPES = {
    1: "Physical Entity",
    2: "Abstract Concept",
    3: "Event/Process",
    4: "Attribute/State",
    5: "Spatiotemporal Unit",
    6: "Collective/System",
    7: "Media Element"
}


class EntityAnalyzer:
    """Entity analyzer."""

    def __init__(self, triples_file: str):
        """
        Initialize the analyzer.

        Args:
            triples_file: Path to the triples JSON file
        """
        self.triples_file = Path(triples_file)
        self.data = self._load_data()
        self.entity_stats = {}
        self.total_events = len(self.data.get('events', []))

    def _load_data(self) -> dict:
        """Load triple data."""
        with open(self.triples_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    def analyze(self):
        """Compute statistics for all entities."""
        print(f"Analyzing entities across {self.total_events} events...")

        # Boundary check
        if self.total_events == 0:
            print("⚠️  Warning: no event data")
            return

        # Temporary statistics
        # Note: do not create defaultdict(int) directly inside a lambda, otherwise all entities would share the same object
        def make_entity_info():
            return {
                'global_freq': 0,           # global occurrence count
                'event_ids': set(),         # events in which the entity appears
                'as_subject': 0,            # count as subject
                'as_object': 0,             # count as object
                'type_counts': defaultdict(int),  # entity type counts (used to determine the primary type)
                'local_importance': [],     # local importance in each event
            }

        entity_info = defaultdict(make_entity_info)

        # Iterate over all events and triples
        for event in self.data.get('events', []):
            event_id = event['event_id']
            triples = event.get('triples', [])

            # Local frequency of each entity within this event
            event_entity_freq = defaultdict(int)

            for triple in triples:
                subject = triple['subject']
                obj = triple['object']
                subject_type = triple.get('subject_type', 1)
                object_type = triple.get('object_type', 1)

                # Subject statistics
                entity_info[subject]['global_freq'] += 1
                entity_info[subject]['event_ids'].add(event_id)
                entity_info[subject]['as_subject'] += 1
                entity_info[subject]['type_counts'][subject_type] += 1
                event_entity_freq[subject] += 1

                # Object statistics
                entity_info[obj]['global_freq'] += 1
                entity_info[obj]['event_ids'].add(event_id)
                entity_info[obj]['as_object'] += 1
                entity_info[obj]['type_counts'][object_type] += 1
                event_entity_freq[obj] += 1

            # Local importance of each entity in this event (normalized frequency)
            if event_entity_freq:
                max_freq = max(event_entity_freq.values())
                for entity, freq in event_entity_freq.items():
                    local_imp = freq / max_freq if max_freq > 0 else 0
                    entity_info[entity]['local_importance'].append(local_imp)

        # Pass 1: compute raw metrics for all entities
        temp_stats = {}
        all_log_freqs = []
        all_coverages = []
        all_local_imps = []
        all_subject_ratios = []

        for entity, info in entity_info.items():
            event_coverage = len(info['event_ids']) / self.total_events
            avg_local_importance = sum(info['local_importance']) / len(info['local_importance']) if info['local_importance'] else 0
            subject_ratio = info['as_subject'] / info['global_freq'] if info['global_freq'] > 0 else 0
            log_freq = math.log1p(info['global_freq'])

            temp_stats[entity] = {
                'log_freq': log_freq,
                'event_coverage': event_coverage,
                'avg_local_importance': avg_local_importance,
                'subject_ratio': subject_ratio,
                'info': info
            }

            all_log_freqs.append(log_freq)
            all_coverages.append(event_coverage)
            all_local_imps.append(avg_local_importance)
            all_subject_ratios.append(subject_ratio)

        # Maximum of each metric (for normalization)
        max_log_freq = max(all_log_freqs) if all_log_freqs else 1.0
        max_coverage = max(all_coverages) if all_coverages else 1.0
        max_local_imp = max(all_local_imps) if all_local_imps else 1.0
        max_subject_ratio = max(all_subject_ratios) if all_subject_ratios else 1.0

        # Pass 2: normalize and compute the final score
        for entity, stats in temp_stats.items():
            info = stats['info']

            # Normalize to [0, 1]
            norm_log_freq = stats['log_freq'] / max_log_freq if max_log_freq > 0 else 0
            norm_coverage = stats['event_coverage'] / max_coverage if max_coverage > 0 else 0
            norm_local_imp = stats['avg_local_importance'] / max_local_imp if max_local_imp > 0 else 0
            norm_subject_ratio = stats['subject_ratio'] / max_subject_ratio if max_subject_ratio > 0 else 0

            # Combined importance score (weighted average; all metrics normalized to [0, 1])
            importance_score = (
                norm_log_freq * 0.3 +           # 30%: global frequency (log-scaled)
                norm_coverage * 0.4 +           # 40%: event coverage (most important)
                norm_local_imp * 0.2 +          # 20%: average local importance
                norm_subject_ratio * 0.1        # 10%: subject ratio
            )

            # Determine the primary type (most frequent type, from the collected type_counts)
            type_counts = info['type_counts']
            primary_type = max(type_counts.items(), key=lambda x: x[1])[0] if type_counts else 1

            self.entity_stats[entity] = {
                'global_freq': info['global_freq'],
                'event_count': len(info['event_ids']),
                'event_coverage': stats['event_coverage'],
                'as_subject': info['as_subject'],
                'as_object': info['as_object'],
                'subject_ratio': stats['subject_ratio'],
                'avg_local_importance': stats['avg_local_importance'],
                'importance_score': importance_score,
                'primary_type': primary_type,
                'type_name': ENTITY_TYPES.get(primary_type, "Unknown")
            }

        print(f"✓ Analysis complete: {len(self.entity_stats)} unique entities")

    def get_key_entities(
        self,
        top_k: int = 50,
        top_p: float = None,
        min_freq: int = 1,
        min_event_coverage: float = 0.0,
        min_events: int = 1,
        entity_types: List[int] = None,
        exclude_types: List[int] = None,
        min_importance: float = 0.0,
        exclude_meta_keywords: bool = False
    ) -> List[Tuple[str, Dict]]:
        """
        Get the list of key entities.

        Args:
            top_k: Return the top K entities
            top_p: Return the top fraction p of entities (range 0-1, e.g. 0.3 means top 30%)
            min_freq: Minimum global frequency
            min_event_coverage: Minimum event coverage (0-1)
            min_events: Minimum number of events (cross-event entities)
            entity_types: Keep only entities of these types (None means all)
            exclude_types: Exclude entities of these types
            min_importance: Minimum importance score
            exclude_meta_keywords: Whether to exclude entities containing meta-information keywords

        Returns:
            Entities sorted by importance [(entity, stats), ...]
            If both top_k and top_p are given, the larger of the two counts is returned
        """
        # Meta-information keyword blacklist (media elements that were misclassified)
        META_KEYWORDS = [
            'video segment', 'camera', 'aerial view', 'scene', 'shot',
            'frame', 'footage', 'clip', 'visual', 'display', 'screen',
            'caption', 'subtitle', 'text overlay', 'scoreboard display',
            'replay', 'slow motion', 'close-up', 'wide shot'
        ]

        filtered = []

        for entity, stats in self.entity_stats.items():
            # Apply filters
            if stats['global_freq'] < min_freq:
                continue
            if stats['event_coverage'] < min_event_coverage:
                continue
            if stats['event_count'] < min_events:
                continue
            if stats['importance_score'] < min_importance:
                continue

            # Type filters
            if entity_types and stats['primary_type'] not in entity_types:
                continue
            if exclude_types and stats['primary_type'] in exclude_types:
                continue

            # Meta-information keyword filter
            if exclude_meta_keywords:
                entity_lower = entity.lower()
                if any(keyword in entity_lower for keyword in META_KEYWORDS):
                    continue

            filtered.append((entity, stats))

        # Sort by importance score
        filtered.sort(key=lambda x: x[1]['importance_score'], reverse=True)

        # Compute the final number to return
        final_count = top_k

        # If top_p is given, compute the proportional count
        if top_p is not None and len(filtered) > 0:
            # top_p means taking the top fraction p of entities
            top_p_count = max(1, int(len(filtered) * top_p))  # return at least 1

            # Take the larger of top_k and top_p
            final_count = max(top_k, top_p_count)

            print(f"\nSelection strategy:")
            print(f"  - Total entities passing filters: {len(filtered)}")
            print(f"  - top_k={top_k} entities")
            print(f"  - top_p={top_p} → {top_p_count} entities (top {top_p*100:.1f}%)")
            print(f"  - Final selection: {final_count} entities (the larger of the two)")

        return filtered[:final_count]

    def print_entity_stats(
        self,
        entities: List[Tuple[str, Dict]],
        show_type: bool = True,
        show_details: bool = True
    ):
        """Print entity statistics."""
        print(f"\n{'='*100}")
        print(f"Key entities ({len(entities)} total)")
        print(f"{'='*100}")

        for i, (entity, stats) in enumerate(entities, 1):
            # Basic information
            type_str = f"[{stats['primary_type']}:{stats['type_name']}]" if show_type else ""
            print(f"\n{i}. {entity} {type_str}")
            print(f"   Importance score: {stats['importance_score']:.2f}")

            if show_details:
                print(f"   - Global frequency: {stats['global_freq']}")
                print(f"   - Event coverage: {stats['event_count']}/{self.total_events} "
                      f"({stats['event_coverage']*100:.1f}%)")
                print(f"   - As subject: {stats['as_subject']} "
                      f"({stats['subject_ratio']*100:.1f}%)")
                print(f"   - As object: {stats['as_object']}")
                print(f"   - Avg. local importance: {stats['avg_local_importance']:.3f}")

    def save_key_entities(
        self,
        entities: List[Tuple[str, Dict]],
        output_file: str
    ):
        """Save key entities to a file."""
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Build the output data
        output_data = {
            'total_entities': len(self.entity_stats),
            'total_events': self.total_events,
            'key_entities_count': len(entities),
            'entity_types': ENTITY_TYPES,
            'key_entities': [
                {
                    'rank': i,
                    'entity': entity,
                    **stats
                }
                for i, (entity, stats) in enumerate(entities, 1)
            ]
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        print(f"\n✓ Key entities saved to: {output_path}")

    def print_type_distribution(self):
        """Print the entity type distribution."""
        type_counts = defaultdict(int)
        for stats in self.entity_stats.values():
            type_counts[stats['primary_type']] += 1

        print(f"\n{'='*100}")
        print("Entity type distribution")
        print(f"{'='*100}")

        for type_id in sorted(type_counts.keys()):
            count = type_counts[type_id]
            percentage = count / len(self.entity_stats) * 100
            type_name = ENTITY_TYPES.get(type_id, "Unknown")
            print(f"{type_id}. {type_name:20s}: {count:5d} ({percentage:5.2f}%)")


def main():
    parser = argparse.ArgumentParser(
        description="Identify and analyze key entities in the knowledge graph",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:

1. Basic - top 50 key entities, excluding media elements and meta-information:
   python identify_key_entities.py --input event_triples.json --exclude-types 7 --exclude-meta

2. Only physical entities and collectives/systems (core entities such as people, teams):
   python identify_key_entities.py --input event_triples.json --types 1 6 --exclude-meta

3. Exclude spatiotemporal units and media elements (drop time expressions and technical elements):
   python identify_key_entities.py --input event_triples.json --exclude-types 5 7 --exclude-meta

4. High-frequency entities (at least 20 occurrences, covering more than 10% of events):
   python identify_key_entities.py --input event_triples.json --min-freq 20 --min-coverage 0.1 --exclude-meta

5. Export the top 100 key entities to JSON:
   python identify_key_entities.py --input event_triples.json --top-k 100 --output key_entities.json --exclude-meta

Entity type codes:
  1: Physical Entity (people, creatures, objects, buildings, locations, natural environments)
  2: Abstract Concept (emotions, values, themes, rules, identities)
  3: Event/Process (actions, activities, accidents, long-term processes)
  4: Attribute/State (color, size, posture, expression, damage state, role state)
  5: Spatiotemporal Unit (time points, time intervals, shot segments, screen regions)
  6: Collective/System (groups, crowds, teams, organizations, institutional systems)
  7: Media Element (subtitles, narration, titles, UI elements, icons, music, sound effects)
        """
    )

    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input triples JSON file (event_triples.json)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output key entities JSON file (optional)'
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=50,
        help='Return the top K key entities (default: 50)'
    )
    parser.add_argument(
        '--top-p',
        type=float,
        default=None,
        help='Return the top fraction p of key entities (range 0-1, e.g. 0.3 means top 30%%). If both --top-k and --top-p are given, the larger count is returned'
    )
    parser.add_argument(
        '--min-freq',
        type=int,
        default=1,
        help='Minimum global frequency (default: 1)'
    )
    parser.add_argument(
        '--min-coverage',
        type=float,
        default=0.0,
        help='Minimum event coverage, range 0-1 (default: 0.0)'
    )
    parser.add_argument(
        '--min-events',
        type=int,
        default=2,
        help='Minimum number of events, used to keep cross-event entities (default: 2)'
    )
    parser.add_argument(
        '--min-importance',
        type=float,
        default=0.0,
        help='Minimum importance score (default: 0.0)'
    )
    parser.add_argument(
        '--types',
        type=int,
        nargs='+',
        default=[1, 6],
        help='Keep only entities of these types, space-separated (default: 1 6, i.e., Physical Entity and Collective/System)'
    )
    parser.add_argument(
        '--exclude-types',
        type=int,
        nargs='+',
        default=None,
        help='Exclude entities of these types, space-separated (e.g., --exclude-types 3 7)'
    )
    parser.add_argument(
        '--exclude-meta',
        action='store_true',
        help='Exclude entities containing meta-information keywords (e.g., video segment, camera)'
    )
    parser.add_argument(
        '--show-distribution',
        action='store_true',
        help='Show entity type distribution statistics'
    )
    parser.add_argument(
        '--no-details',
        action='store_true',
        help='Do not show detailed statistics'
    )

    args = parser.parse_args()

    # Initialize the analyzer
    analyzer = EntityAnalyzer(args.input)

    # Analyze entities
    analyzer.analyze()

    # Show the type distribution
    if args.show_distribution:
        analyzer.print_type_distribution()

    # Get key entities
    key_entities = analyzer.get_key_entities(
        top_k=args.top_k,
        top_p=args.top_p,
        min_freq=args.min_freq,
        min_event_coverage=args.min_coverage,
        min_events=args.min_events,
        entity_types=args.types,
        exclude_types=args.exclude_types,
        min_importance=args.min_importance,
        exclude_meta_keywords=args.exclude_meta
    )

    # Print key entities
    analyzer.print_entity_stats(
        key_entities,
        show_type=True,
        show_details=not args.no_details
    )

    # Save to file
    if args.output:
        analyzer.save_key_entities(key_entities, args.output)


if __name__ == '__main__':
    main()

