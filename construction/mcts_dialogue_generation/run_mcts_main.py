"""
MCTS dialogue generation entry point (V2).

Runs the full MCTS search using the mcts_tree_v2 architecture.
"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

# Core modules
from data_loader import VideoEventGraph
from data_structures import ExplorationState, NodeID
from llm_interface import MockLLM, TransformersLLM, OpenAICompatibleLLM
from rollout_simulator import RolloutSimulator, RolloutConfig
from judge_evaluator import JudgeEvaluator
from mcts_logger import MCTSLogger
from mcts_tree_v2 import MCTS, MCTSConfig
from video_summary import VideoSummaryGenerator
from checkpoint_manager import CheckpointManager


def _score_from_simulation(sim_data: dict, iter_data: dict) -> float:
    """Prefer the weighted score; fall back to the next key when a value is None."""
    for key in ("combined_score", "backprop_reward", "reward"):
        value = sim_data.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    try:
        return float(iter_data.get("reward", 0))
    except (TypeError, ValueError):
        return 0.0


def _optional_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_best_dialogue(log_dir: Path, output_dir: Path, video_id: str) -> dict:
    """
    Extract the highest-scoring dialogue from the MCTS logs and save it.
    
    Args:
        log_dir: MCTS log directory
        output_dir: Output directory
        video_id: Video ID
    
    Returns:
        Dict for the best dialogue with score, iteration info and dialogue content
    """
    log_dir = Path(log_dir)
    iterations_file = log_dir / "iterations.jsonl"
    
    if not iterations_file.exists():
        print(f"⚠️  Warning: iterations.jsonl not found in {log_dir}")
        return None
    
    # Scan all iterations for the highest weighted score; scores are read from
    # simulation_*.json first rather than relying only on iterations.jsonl.
    best_iteration = None
    best_reward = -1
    best_sim_data = None
    
    with open(iterations_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            sim_file = log_dir / f"simulation_{data['iteration']:04d}.json"
            if not sim_file.exists():
                continue
            try:
                with open(sim_file, 'r', encoding='utf-8') as sf:
                    sim_data = json.load(sf)
                dialogue = sim_data.get('dialogue', [])
                if not dialogue:
                    continue
                reward = _score_from_simulation(sim_data, data)
            except Exception:
                continue
            if reward > best_reward:
                best_reward = reward
                best_iteration = data
                best_sim_data = sim_data
    
    if not best_iteration:
        print(f"⚠️  Warning: No valid iterations found")
        return None
    
    if best_sim_data is None:
        print(f"⚠️  Warning: No valid simulation data found")
        return None
    sim_data = best_sim_data
    
    # Build the best-dialogue output
    best_dialogue_data = {
        'video_id': video_id,
        'best_iteration': best_iteration['iteration'],
        'reward': best_reward,
        'backprop_reward': sim_data.get('backprop_reward', best_reward),
        'judge_reward': sim_data.get('judge_reward'),
        'time_coverage': sim_data.get('time_coverage'),
        'combined_score': sim_data.get('combined_score', best_reward),
        'timestamp': best_iteration['timestamp'],
        'selected_node': best_iteration['selected_node'],
        'action_type': best_iteration['action_type'],
        'num_turns': len(sim_data.get('dialogue', [])),
        'dialogue': sim_data.get('dialogue', []),
        'trajectory': sim_data.get('full_path', []),
        'log_directory': str(log_dir)
    }
    
    # Save the best dialogue
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    best_dialogue_file = output_dir / f"best_dialogue_{video_id}_{timestamp}.json"
    
    with open(best_dialogue_file, 'w', encoding='utf-8') as f:
        json.dump(best_dialogue_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*60}")
    print(f"✨ Best Dialogue Extracted!")
    print(f"{'='*60}")
    print(f"📊 Best Iteration: {best_iteration['iteration']}")
    print(f"🏆 Weighted Reward Score: {best_reward:.3f}")
    judge_reward = _optional_float(sim_data.get('judge_reward'))
    if judge_reward is not None:
        print(f"🧑‍⚖️ Judge Reward: {judge_reward:.3f}")
    time_coverage = sim_data.get('time_coverage') or {}
    coverage_score = (
        _optional_float(time_coverage.get('score'))
        if isinstance(time_coverage, dict) else None
    )
    if coverage_score is not None:
        print(f"⏱️ Time Coverage: {coverage_score:.3f}")
    print(f"💬 Number of Turns: {len(sim_data.get('dialogue', []))}")
    print(f"📁 Saved to: {best_dialogue_file}")
    print(f"{'='*60}\n")
    
    # Print the dialogue
    print("📝 Best Dialogue Content:")
    print("-" * 60)
    for turn in sim_data.get('dialogue', []):
        print(f"\nQ: {turn['q']}")
        print(f"A: {turn['a']}")
    print("-" * 60)
    
    return best_dialogue_data


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="MCTS dialogue generation (V2)")
    
    # Data paths
    parser.add_argument("--data_dir", type=str, required=True,
                      help="Event-graph (knowledge graph) data directory for one video")
    parser.add_argument("--event_analysis_dir", type=str,
                      default="./event_analysis",
                      help="Event analysis directory (contains <video_id>.json)")
    parser.add_argument("--output_dir", type=str,
                      default="./mcts_outputs",
                      help="Output directory")
    parser.add_argument("--log_dir", type=str,
                      default="./mcts_logs",
                      help="Log directory")
    
    # LLM configuration
    parser.add_argument("--llm_type", type=str, default="transformers",
                      choices=["mock", "transformers", "openai", "dashscope"],
                      help="LLM type")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-27B",
                      help="Local model path or Hugging Face model ID (for transformers)")
    parser.add_argument("--api_key", type=str, default="",
                      help="API key (for openai/dashscope)")
    
    # MCTS configuration
    parser.add_argument("--num_iterations", type=int, default=100,
                      help="Number of MCTS iterations")
    parser.add_argument("--num_roots", type=int, default=3,
                      help="Number of initial root nodes")
    parser.add_argument("--c_param", type=float, default=1.0,
                      help="UCT exploration constant")
    
    # Rollout configuration
    parser.add_argument("--max_steps", type=int, default=30,
                      help="Maximum steps per rollout")
    parser.add_argument("--max_dialogue_turns", type=int, default=10,
                      help="Maximum number of dialogue turns")
    
    # Judge scoring configuration
    parser.add_argument("--scoring_scale", type=int, default=10,
                      choices=[5, 10],
                      help="Judge scoring scale: 5-point or 10-point")
    
    # Misc
    parser.add_argument("--random_seed", type=int, default=42,
                      help="Random seed")
    parser.add_argument("--video_id", type=str, default="",
                      help="Video ID (derived from data_dir if empty)")
    
    # Checkpointing / resume
    parser.add_argument("--checkpoint_interval", type=int, default=10,
                      help="Save a checkpoint every N iterations (0 disables)")
    parser.add_argument("--resume_from", type=str, default="",
                      help="Resume from a checkpoint file (e.g., checkpoint.pkl)")
    parser.add_argument("--auto_resume", action="store_true",
                      help="Resume automatically from a checkpoint without interactive confirmation")
    
    return parser.parse_args()


def extract_video_id(data_dir: str) -> str:
    """Derive the video ID from the data directory name."""
    parts = Path(data_dir).name.split("_")
    # Drop model-name parts
    video_id = "_".join([p for p in parts if not p.startswith("qwen")])
    return video_id.strip("_")


def initialize_llm(args):
    """Initialize the LLM."""
    print(f"\n[LLM] Initializing {args.llm_type} LLM...")
    
    if args.llm_type == "mock":
        llm = MockLLM()
        print("  ✓ Using Mock LLM (for testing)")
    
    elif args.llm_type == "transformers":
        if not args.model_path:
            raise ValueError("--model_path is required for transformers LLM")
        llm = TransformersLLM(
            model_path=args.model_path,
            device="cuda:0",  # Each job is restricted via CUDA_VISIBLE_DEVICES, so cuda:0 is used
        )
        print(f"  ✓ Loaded Transformers model: {args.model_path}")
    
    elif args.llm_type == "openai":
        if not args.api_key:
            raise ValueError("--api_key is required for OpenAI LLM")
        llm = OpenAICompatibleLLM(
            api_key=args.api_key,
            model_name="gpt-4",
            base_url="https://api.openai.com/v1"
        )
        print("  ✓ Connected to OpenAI API")
    
    else:
        raise ValueError(f"Unsupported LLM type: {args.llm_type}")
    
    return llm


def main():
    """Main entry point."""
    args = parse_args()
    
    # Determine the video ID
    if not args.video_id:
        args.video_id = extract_video_id(args.data_dir)
    
    print("="*80)
    print("MCTS Dialogue Generation (V2)")
    print("="*80)
    print(f"Video ID: {args.video_id}")
    print(f"Data Dir: {args.data_dir}")
    print(f"Output Dir: {args.output_dir}")
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    try:
        # ========== Step 1: load data ==========
        print("\n[Step 1/7] Loading video event graph...")
        graph = VideoEventGraph.load_from_directory(args.data_dir)
        
        print(f"  ✓ Events: {len(graph.events)}")
        print(f"  ✓ Core entities: {len(graph.core_entities)}")
        print(f"  ✓ Total triples: {sum(len(e.triples) for e in graph.events.values())}")

        # Fill in event summaries and descriptions from the event_analysis file
        _ea_file = os.path.join(args.event_analysis_dir, f"{args.video_id}.json")
        if not os.path.exists(_ea_file):
            _ea_file = os.path.join(args.event_analysis_dir,
                                    f"{args.video_id}_description_iterative_events_thinking.json")
        if os.path.exists(_ea_file):
            try:
                with open(_ea_file, 'r', encoding='utf-8') as _f:
                    _ea_data = json.load(_f)
                _enriched = 0
                for _item in _ea_data.get('final_timeline', []):
                    if _item.get('type') != 'event':
                        continue
                    _eid = _item.get('event_id')
                    if _eid in graph.events:
                        graph.events[_eid].summary = _item.get('summary', '') or ''
                        graph.events[_eid].description = _item.get('detailed_description', '') or ''
                        _enriched += 1
                print(f"  ✓ Enriched {_enriched} events with summary/description from event_analysis")
            except Exception as _e:
                print(f"  ⚠️  Failed to enrich events from event_analysis: {_e}")
        else:
            print(f"  ⚠️  event_analysis file not found, events will have empty summary/description")

        # ========== Step 2: initialize the main LLM ==========
        print("\n[Step 2/7] Initializing Main LLM for Video Summary...")
        llm = initialize_llm(args)
        
        # ========== Step 2.5: generate the video summary ==========
        print("\n[Step 2.5/7] Generating video summary...")
        summary_gen = VideoSummaryGenerator(llm=llm)  # The summary is generated by the main LLM
        
        
        # Locate the event_analysis file: {video_id}.json first, then the alternative suffixed name
        _ea_candidates = [
            os.path.join(args.event_analysis_dir, f"{args.video_id}.json"),
            os.path.join(args.event_analysis_dir,
                         f"{args.video_id}_description_iterative_events_thinking.json"),
        ]
        event_analysis_file = next((p for p in _ea_candidates if os.path.exists(p)), None)

        # The overall video summary is always generated by the LLM with the
        # "Overall video summary" prompt (video_summary._build_narrative_summary_prompt);
        # template-based summaries are not used. The cache file name carries "_llm".
        summary_path = os.path.join(args.output_dir, f"video_summary_llm_{args.video_id}.txt")
        _existing_summary = ""
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
                _existing_summary = f.read().strip()

        if _existing_summary:
            print(f"  Found existing LLM video summary at: {summary_path}")
            video_summary = _existing_summary
            print(f"  ✓ Loaded existing summary: {len(video_summary)} characters")
        elif args.llm_type == "mock":
            video_summary = summary_gen.generate_summary(graph, use_llm=False)
        else:
            print(f"  Generating narrative summary with the main LLM")
            video_summary = summary_gen.generate_summary(graph, use_llm=True, allow_fallback=False)
            with open(summary_path, "w", encoding="utf-8") as f:
                f.write(video_summary)
            print(f"  ✓ Summary saved to: {summary_path}")
        
        print("\n" + "="*40)
        print("VIDEO SUMMARY (USED FOR JUDGE EVALUATION):")
        print("-" * 40)
        print(video_summary)
        print("="*40 + "\n")
        print(f"  ✓ Summary generated: {len(video_summary)} characters")
        
        # ========== Step 3.5: compute event importance (uses the summary) ==========
        print("\n[Step 3.5/7] Calculating event importance scores...")
        
        # Event importance is scored with the main LLM (--model_path, e.g. Qwen3.5-27B).
        summary_gen.llm = None
        del summary_gen
        
        from event_importance import calculate_event_importance_llm
        
        # Cache file path (the original input files are not modified)
        importance_cache_file = os.path.join(
            args.output_dir, 
            f"event_importance_cache_main_llm_{args.video_id}.json"  # Cache name specific to main-LLM scoring
        )
        
        if args.llm_type != "mock":
            calculate_event_importance_llm(
                events=graph.events,
                video_summary=video_summary,
                llm_interface=llm,
                cache_file=importance_cache_file
            )
        else:
            print("  ⚠️  Skipping importance calculation (mock mode)")
            
        
        # ========== Step 4: initialize the Judge evaluator ==========
        print("\n[Step 4/7] Initializing Judge Evaluator...")
        judge_evaluator = JudgeEvaluator(
            graph=graph,
            judge_llm=llm if args.llm_type != "mock" else None,  # Mock mode uses heuristics
            video_summary=video_summary,
            scoring_scale=args.scoring_scale
        )
        print(f"  ✓ Judge evaluator ready (scoring_scale={args.scoring_scale})")
        
        # ========== Step 5: initialize the logger ==========
        print("\n[Step 5/7] Initializing Logger...")
        logger = MCTSLogger(
            output_dir=args.log_dir,
            video_id=args.video_id
        )
        print(f"  ✓ Logger initialized: {logger.log_dir}")
        
        # ========== Step 6: configure and run MCTS ==========
        print("\n[Step 6/7] Running MCTS Search...")
        print(f"  Iterations: {args.num_iterations}")
        print(f"  Initial Roots: {args.num_roots}")
        print(f"  UCT c-param: {args.c_param}")
        print(f"  Random Seed: {args.random_seed}")
        print("-"*80)
        
        # Configuration
        mcts_config = MCTSConfig(
            c_param=args.c_param,
            max_iterations=args.num_iterations,
            max_depth=args.max_steps,
            num_initial_roots=args.num_roots,
            max_step_count=args.max_steps,
            max_ask_count=args.max_dialogue_turns,
        )
        
        rollout_config = RolloutConfig(
            B_total=args.max_steps,
            max_dialogue_turns=args.max_dialogue_turns,
            policy_temperature=0.0,  # Greedy decoding
            policy_max_tokens=8192,
            judge_temperature=0.0,
            judge_max_tokens=8192
        )
        
        # Create the RolloutSimulator
        rollout_simulator = RolloutSimulator(
            graph=graph,
            policy_llm=llm,
            judge_llm=llm,
            config=rollout_config,
            global_summary=video_summary
        )
        
        # Create the MCTS instance
        mcts = MCTS(
            graph=graph,
            rollout_simulator=rollout_simulator,
            config=mcts_config,
            random_seed=args.random_seed,
            logger=logger,
            judge_evaluator=judge_evaluator,
            video_summary=video_summary
        )
        
        # Checkpoint file path
        checkpoint_file = os.path.join(args.output_dir, f"checkpoint_{args.video_id}.pkl")
        mcts.checkpoint_file = checkpoint_file
        
        # Check whether to resume from a checkpoint
        start_iteration = 0
        resumed = False
        
        if args.resume_from and os.path.exists(args.resume_from):
            print(f"\n{'='*60}")
            print(f"🔄 Resuming from checkpoint: {args.resume_from}")
            print(f"{'='*60}")
            try:
                start_iteration = mcts.load_checkpoint(args.resume_from)
                resumed = True
            except ValueError as exc:
                print(f"⚠️  Checkpoint incompatible, starting fresh: {exc}")
                start_iteration = 0
                resumed = False
            print(f"{'='*60}\n")
        elif os.path.exists(checkpoint_file) and args.checkpoint_interval > 0:
            # Auto-detect a checkpoint
            print(f"\n{'='*60}")
            print(f"🔍 Found existing checkpoint: {checkpoint_file}")
            
            if args.auto_resume:
                print("🔄 Auto-resume enabled, loading checkpoint...")
                try:
                    start_iteration = mcts.load_checkpoint(checkpoint_file)
                    resumed = True
                except ValueError as exc:
                    print(f"⚠️  Checkpoint incompatible, starting fresh: {exc}")
                    start_iteration = 0
                    resumed = False
            else:
                user_input = input("Resume from checkpoint? [y/N]: ").strip().lower()
                if user_input == 'y':
                    try:
                        start_iteration = mcts.load_checkpoint(checkpoint_file)
                        resumed = True
                    except ValueError as exc:
                        print(f"⚠️  Checkpoint incompatible, starting fresh: {exc}")
                        start_iteration = 0
                        resumed = False
                else:
                    print("Starting fresh run...")
            
            print(f"{'='*60}\n")
        
        # Initialize root nodes only when not resuming
        if not resumed:
            print("\nInitializing root nodes...")
            mcts.initialize_roots(num_roots=args.num_roots)
        
        # Run the search
        print("\nStarting MCTS search...")
        roots = mcts.search(
            num_iterations=args.num_iterations,
            checkpoint_interval=args.checkpoint_interval,
            start_iteration=start_iteration
        )
        
        # ========== Step 7: extract and save results (highest score) ==========
        print("\n[Step 7/7] Extracting best dialogues (by weighted reward)...")

        # Extract only from this run's logger directory; older logs may use a
        # different (judge-only) reward and must not be mixed in.
        results = []
        best_reward_global = -1.0
        best_dialogue_global = None
        best_meta_global = {}

        all_log_dirs = [logger.log_dir]
        for log_dir_path in all_log_dirs:
            iter_file = os.path.join(log_dir_path, "iterations.jsonl")
            if not os.path.exists(iter_file):
                continue
            with open(iter_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except Exception:
                        continue
                    sim_file = os.path.join(log_dir_path, f"simulation_{data['iteration']:04d}.json")
                    if not os.path.exists(sim_file):
                        continue
                    try:
                        with open(sim_file, 'r', encoding='utf-8') as sf:
                            sim_data = json.load(sf)
                        dialogue = sim_data.get('dialogue', [])
                        if not dialogue:
                            continue
                        reward = _score_from_simulation(sim_data, data)
                        if reward > best_reward_global:
                            best_reward_global = reward
                            best_dialogue_global = dialogue
                            best_meta_global = {
                                **data,
                                'judge_reward': sim_data.get('judge_reward'),
                                'time_coverage': sim_data.get('time_coverage'),
                                'combined_score': sim_data.get('combined_score', reward),
                            }
                    except Exception:
                        continue

        if best_dialogue_global:
            results.append({
                'root_entity': best_meta_global.get('selected_node', ''),
                'root_event': best_meta_global.get('selected_root', ''),
                'best_iteration': best_meta_global.get('iteration', -1),
                'avg_reward': best_reward_global,
                'judge_reward': best_meta_global.get('judge_reward'),
                'time_coverage': best_meta_global.get('time_coverage'),
                'combined_score': best_meta_global.get('combined_score', best_reward_global),
                'dialogue': best_dialogue_global,
                'num_turns': len(best_dialogue_global)
            })
            print(f"\n  Best iteration: {best_meta_global.get('iteration', -1)}")
            print(f"  Best weighted reward: {best_reward_global:.3f}")
            judge_reward = _optional_float(best_meta_global.get('judge_reward'))
            if judge_reward is not None:
                print(f"  Judge reward: {judge_reward:.3f}")
            tc = best_meta_global.get('time_coverage') or {}
            coverage_score = _optional_float(tc.get('score')) if isinstance(tc, dict) else None
            if coverage_score is not None:
                print(f"  Time coverage: {coverage_score:.3f}")
            print(f"  Dialogue turns: {len(best_dialogue_global)}")
        else:
            print("  ⚠️  No valid dialogue found in any iteration log")
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(args.output_dir, f"mcts_dialogues_{args.video_id}_{timestamp}.json")
        
        output_data = {
            'video_id': args.video_id,
            'timestamp': timestamp,
            'config': {
                'num_iterations': args.num_iterations,
                'num_roots': args.num_roots,
                'c_param': args.c_param,
                'max_steps': args.max_steps,
                'max_dialogue_turns': args.max_dialogue_turns,
                'scoring_scale': args.scoring_scale,
                'random_seed': args.random_seed,
                'llm_type': args.llm_type
            },
            'statistics': {
                'total_simulations': mcts.total_simulations,
                'cache_hits': mcts.cache_hits,
                'num_roots': len(roots)
            },
            'results': results
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ Results saved to: {output_file}")
        
        # ========== Extract the best dialogue ==========
        try:
            best_dialogue = extract_best_dialogue(
                log_dir=logger.log_dir,
                output_dir=Path(args.output_dir),
                video_id=args.video_id
            )
        except Exception as e:
            print(f"⚠️  Warning: Failed to extract best dialogue: {e}")
        
        # ========== Done ==========
        print("\n" + "="*80)
        print("MCTS Dialogue Generation Completed!")
        print("="*80)
        print(f"Total time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Output file: {output_file}")
        print(f"Log directory: {logger.log_dir}")
        print("="*80)
        
        return 0
        
    except Exception as e:
        print(f"\n✗ Error occurred: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"\n✗ Fatal error (e.g. CUDA/init): {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

