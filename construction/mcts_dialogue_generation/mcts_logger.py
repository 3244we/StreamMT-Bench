"""
MCTS search result logger.

Features:
1. Log details of every iteration
2. Save intermediate results (every 10 iterations)
3. Save final results and statistics
4. Generate a summary report
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import asdict

from time_coverage import compute_time_coverage, compute_combined_score


class MCTSLogger:
    """MCTS search logger."""

    def __init__(
        self,
        output_dir: str,
        video_id: str,
        video_duration: Optional[float] = None,
    ):
        self.output_dir = output_dir
        self.video_id = video_id
        # video_duration is used to compute each dialogue's time coverage
        # (compute_time_coverage normalizes by total video seconds). None is allowed
        # for backward compatibility; then the span/bin terms become 0 and only
        # uniformity provides a weak signal.
        self.video_duration: Optional[float] = (
            float(video_duration) if video_duration is not None else None
        )
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create output directories
        self.log_dir = os.path.join(output_dir, f"mcts_logs_{self.video_id}_{self.session_id}")
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Log files
        self.iteration_log_file = os.path.join(self.log_dir, "iterations.jsonl")
        self.stats_log_file = os.path.join(self.log_dir, "stats.json")
        self.dialogue_log_file = os.path.join(self.log_dir, "dialogues.json")
        
        # Run records
        self.iteration_logs = []
        self.stats_history = []
        
        print(f"📁 Log directory: {self.log_dir}")
        if self.video_duration is not None:
            print(f"   video_duration = {self.video_duration:.2f}s "
                  f"(used for time-coverage scoring)")
    
    def log_initialization(self, config: Dict, roots_info: List[Dict]):
        """Log initialization info."""
        init_info = {
            "timestamp": datetime.now().isoformat(),
            "video_id": self.video_id,
            "session_id": self.session_id,
            "config": config,
            "roots": roots_info
        }
        
        init_file = os.path.join(self.log_dir, "initialization.json")
        with open(init_file, 'w', encoding='utf-8') as f:
            json.dump(init_info, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Initialization logged: {init_file}")
    
    def log_iteration(
        self,
        iteration: int,
        selected_root: str,
        selected_node: str,
        action_type: str,
        reward: float,
        cache_hit: bool,
        stats: Dict
    ):
        """Log a single iteration."""
        log_entry = {
            "iteration": iteration,
            "timestamp": datetime.now().isoformat(),
            "selected_root": selected_root,
            "selected_node": selected_node,
            "action_type": action_type,
            "reward": reward,
            "cache_hit": cache_hit,
            "stats": stats
        }
        
        self.iteration_logs.append(log_entry)
        
        # Append to the JSONL file
        with open(self.iteration_log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
    
    def log_stats(self, iteration: int, stats: Dict):
        """Log statistics."""
        stats_entry = {
            "iteration": iteration,
            "timestamp": datetime.now().isoformat(),
            **stats
        }
        
        self.stats_history.append(stats_entry)
    
    # Note: log_simulation_result() is the only simulation logging entry point;
    # it writes simulation_{iteration}.json.

    def log_simulation_result(
        self,
        iteration: int,
        node_state: Any,
        final_state: Any,
        trajectory: List[Dict],
        reward: float,
        is_from_root: bool,
        judge_reward: Optional[float] = None,
        time_coverage: Optional[Dict] = None,
        combined_score: Optional[float] = None,
        judge_valid: Optional[bool] = None,
    ):
        """Log detailed simulation results.

        Each turn's timestamp / used_facts / num_facts are taken directly from
        final_state.ask_times and final_state.used_facts, so downstream code does
        not need to recover them from logs with regexes.
        ``reward`` is the weighted reward actually used for MCTS backpropagation;
        ``judge_reward`` keeps the raw normalized Judge score for later analysis.
        """
        ask_times = list(getattr(final_state, "ask_times", []) or [])
        used_facts_list = list(getattr(final_state, "used_facts", []) or [])

        dialogue_payload: List[Dict] = []
        for i, (q, a) in enumerate(final_state.dialogue):
            ts_raw = ask_times[i] if i < len(ask_times) else None
            try:
                ts_val = float(ts_raw) if ts_raw is not None else None
            except (TypeError, ValueError):
                ts_val = None
            facts = list(used_facts_list[i]) if i < len(used_facts_list) else []
            dialogue_payload.append({
                "turn": i + 1,
                "q": q,
                "a": a,
                "timestamp": ts_val,
                "timestamp_source": "t_seen",
                "used_facts": facts,
                "num_facts": len(facts),
            })

        # Time-coverage score (independent of reward; auxiliary ranking signal).
        # Computed when each dialogue is saved so downstream collection can read it
        # directly without access to the graph.
        coverage = time_coverage
        if not isinstance(coverage, dict):
            coverage = compute_time_coverage(
                [t.get("timestamp") for t in dialogue_payload],
                self.video_duration,
            )
        if judge_reward is None:
            # Backward compatibility: if judge_reward is not given, treat reward as the raw score.
            judge_reward = reward
        if combined_score is None:
            combined_score = compute_combined_score(
                reward_normalized=judge_reward,
                coverage_score=coverage.get("score"),
            )

        sim_detail = {
            "iteration": iteration,
            "timestamp": datetime.now().isoformat(),
            "start_node": str(node_state.current_node),
            "final_node": str(final_state.current_node),
            # reward is the weighted score actually used by MCTS backpropagation.
            "reward": reward,
            "backprop_reward": reward,
            "judge_reward": judge_reward,
            # Whether all validity gates passed (J_qual=0 otherwise); final selection only considers valid dialogues
            "judge_valid": judge_valid,
            # Marks that this simulation's reward is the J used for MCTS backpropagation
            # and final selection: J = 0.7*J_qual + 0.3*J_time (from runtime ask_times)
            "reward_version": "weighted_time_coverage_v1",
            "search_version": "entity_event_pathstate_v1",
            "video_duration": self.video_duration,
            "time_coverage": coverage,
            "combined_score": combined_score,
            "is_from_root": is_from_root,
            "trajectory_steps": len(trajectory),
            "full_path": [str(action) for action in final_state.full_trajectory],
            "dialogue": dialogue_payload,
        }

        sim_file = os.path.join(self.log_dir, f"simulation_{iteration:04d}.json")
        with open(sim_file, 'w', encoding='utf-8') as f:
            json.dump(sim_detail, f, indent=2, ensure_ascii=False)
    
    def save_checkpoint(self, iteration: int, mcts_state: Dict):
        """Save a checkpoint."""
        checkpoint = {
            "iteration": iteration,
            "timestamp": datetime.now().isoformat(),
            "mcts_state": mcts_state
        }
        
        checkpoint_file = os.path.join(self.log_dir, f"checkpoint_{iteration:04d}.json")
        with open(checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(checkpoint, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Checkpoint saved: iteration {iteration}")
    
    def save_final_results(
        self,
        best_reward: float,
        best_dialogues: List[Dict],
        final_stats: Dict,
        best_dialogues_by_combined: Optional[List[Dict]] = None,
        best_combined_score: Optional[float] = None,
    ):
        """Save final results.

        Writes the selected dialogues:
        - ``best_dialogues``: the selected dialogues (valid dialogues tied for the highest
          reward J = alpha*judge_reward + beta*time_coverage, the reward used for MCTS
          backpropagation). ``best_dialogues_by_reward`` / ``best_dialogues_by_combined``
          hold the same list.

        A top-level ``video_duration`` field is also written so that downstream
        collection can recompute coverage without access to the graph.
        """
        by_combined = best_dialogues_by_combined if best_dialogues_by_combined is not None else []

        final_results = {
            "video_id": self.video_id,
            "session_id": self.session_id,
            "timestamp": datetime.now().isoformat(),
            "video_duration": self.video_duration,
            "best_reward": best_reward,
            "best_combined_score": best_combined_score,
            "best_dialogues": best_dialogues,
            "best_dialogues_by_reward": best_dialogues,
            "best_dialogues_by_combined": by_combined,
            "final_stats": final_stats,
        }

        result_file = os.path.join(self.log_dir, "final_results.json")
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(final_results, f, indent=2, ensure_ascii=False)

        print(f"✅ Final results saved: {result_file}")
        print(
            f"   best_reward={best_reward:.4f} (n={len(best_dialogues)}) | "
            f"best_combined={best_combined_score if best_combined_score is None else round(best_combined_score, 4)}"
            f" (n={len(by_combined)})"
        )
    
    def generate_summary_report(self):
        """Generate a summary report."""
        if not self.stats_history:
            return
        
        report = {
            "video_id": self.video_id,
            "session_id": self.session_id,
            "total_iterations": len(self.iteration_logs),
            "stats_summary": {
                "total_simulations": self.stats_history[-1].get('total_simulations', 0),
                "cache_hit_rate": self.stats_history[-1].get('cache_hit_rate', 0),
                "final_roots_count": self.stats_history[-1].get('active_roots', 0),
                "best_root_visits": self.stats_history[-1].get('best_root_visits', 0),
                "best_root_reward": self.stats_history[-1].get('best_root_reward', 0)
            },
            "stats_history": self.stats_history
        }
        
        report_file = os.path.join(self.log_dir, "summary_report.json")
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"📊 Summary report: {report_file}")


class MCTSResultSaver:
    """MCTS result saver (for final outputs)."""
    
    @staticmethod
    def save_dialogue_result(
        output_file: str,
        video_id: str,
        dialogue: List[tuple],
        ask_times: List[float],
        used_facts: List[List[str]],
        metadata: Dict
    ):
        """Save dialogue results."""
        result = {
            "video_id": video_id,
            "timestamp": datetime.now().isoformat(),
            "dialogue": [
                {
                    "turn": i+1,
                    "question": q,
                    "answer": a,
                    "ask_time": ask_times[i] if i < len(ask_times) else None,
                    "used_facts": used_facts[i] if i < len(used_facts) else [],
                    "num_facts": len(used_facts[i]) if i < len(used_facts) else 0
                }
                for i, (q, a) in enumerate(dialogue)
            ],
            "metadata": metadata
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Dialogue saved: {output_file}")
        return result
    
    @staticmethod
    def save_mcts_statistics(
        output_file: str,
        video_id: str,
        roots_stats: List[Dict],
        search_stats: Dict,
        best_path: List[Dict]
    ):
        """Save MCTS statistics."""
        stats = {
            "video_id": video_id,
            "timestamp": datetime.now().isoformat(),
            "roots_statistics": roots_stats,
            "search_statistics": search_stats,
            "best_path": best_path
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        print(f"📊 Statistics saved: {output_file}")
        return stats


if __name__ == "__main__":
    # Smoke test
    logger = MCTSLogger("./test_logs", "test_video")
    
    logger.log_initialization(
        config={"c_param": 2.0, "max_iterations": 100},
        roots_info=[{"entity": "Messi", "event": 5}]
    )
    
    logger.log_iteration(
        iteration=0,
        selected_root="Messi",
        selected_node="Messi@E5",
        action_type="MOVE",
        reward=0.75,
        cache_hit=False,
        stats={"total_visits": 1}
    )
    
    logger.generate_summary_report()
    print("✓ Logger test completed")
