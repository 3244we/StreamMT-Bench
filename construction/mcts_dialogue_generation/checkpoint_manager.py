"""
Checkpoint manager: saves and restores intermediate dialogue-generation results.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime


class CheckpointManager:
    """
    Checkpoint / resume manager.
    
    Features:
    1. Save generated dialogue samples
    2. Save current progress (processed start nodes)
    3. Skip completed samples on resume
    """
    
    def __init__(self, checkpoint_dir: str, session_name: Optional[str] = None):
        """
        Args:
            checkpoint_dir: directory for checkpoint files
            session_name: session name (distinguishes different runs)
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        if session_name is None:
            session_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.session_name = session_name
        
        # File paths
        self.samples_file = self.checkpoint_dir / f"samples_{session_name}.jsonl"
        self.progress_file = self.checkpoint_dir / f"progress_{session_name}.json"
        self.metadata_file = self.checkpoint_dir / f"metadata_{session_name}.json"
        
        # Initialize metadata
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict:
        """Load or create metadata."""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            return {
                "session_name": self.session_name,
                "created_at": datetime.now().isoformat(),
                "total_samples": 0,
                "successful_samples": 0,
                "failed_samples": 0,
                "low_quality_samples": 0,
                "last_update": datetime.now().isoformat()
            }
    
    def _save_metadata(self):
        """Save metadata."""
        self.metadata["last_update"] = datetime.now().isoformat()
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)
    
    def save_sample(self, sample: Dict, success: bool = True):
        """
        Save one dialogue sample.
        
        Args:
            sample: dialogue sample (dialogue, reward, etc.)
            success: whether the sample succeeded
        """
        # Add timestamp
        sample['saved_at'] = datetime.now().isoformat()
        sample['success'] = success
        
        # Append to the jsonl file
        with open(self.samples_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        # Update metadata
        self.metadata["total_samples"] += 1
        if success:
            self.metadata["successful_samples"] += 1
        else:
            self.metadata["failed_samples"] += 1
        
        self._save_metadata()
    
    def save_progress(
        self,
        current_index: int,
        total_count: int,
        processed_nodes: List[str],
        additional_info: Optional[Dict] = None
    ):
        """
        Save current progress.
        
        Args:
            current_index: index of the current sample
            total_count: total number of samples
            processed_nodes: list of processed start nodes
            additional_info: extra information
        """
        progress = {
            "current_index": current_index,
            "total_count": total_count,
            "processed_nodes": processed_nodes,
            "progress_percentage": (current_index / total_count * 100) if total_count > 0 else 0,
            "timestamp": datetime.now().isoformat()
        }
        
        if additional_info:
            progress.update(additional_info)
        
        with open(self.progress_file, 'w', encoding='utf-8') as f:
            json.dump(progress, f, indent=2, ensure_ascii=False)
    
    def load_progress(self) -> Optional[Dict]:
        """
        Load progress information.
        
        Returns:
            progress dict, or None if absent
        """
        if self.progress_file.exists():
            with open(self.progress_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None
    
    def load_samples(self) -> List[Dict]:
        """
        Load all saved samples.
        
        Returns:
            list of samples
        """
        samples = []
        if self.samples_file.exists():
            with open(self.samples_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        samples.append(json.loads(line))
        return samples
    
    def get_processed_nodes(self) -> List[str]:
        """
        Return the list of processed start nodes.
        
        Returns:
            list of node strings (format: entity@eventID)
        """
        samples = self.load_samples()
        processed = []
        for sample in samples:
            if 'start_node' in sample:
                processed.append(sample['start_node'])
        return processed
    
    def should_resume(self) -> bool:
        """
        Whether a previous run should be resumed.
        
        Returns:
            True if a checkpoint exists and can be resumed
        """
        return self.progress_file.exists() and self.samples_file.exists()
    
    def get_resume_info(self) -> Dict:
        """
        Return resume information.
        
        Returns:
            dict with the information needed to resume
        """
        if not self.should_resume():
            return {
                "can_resume": False,
                "message": "No checkpoint found"
            }
        
        progress = self.load_progress()
        samples = self.load_samples()
        
        return {
            "can_resume": True,
            "session_name": self.session_name,
            "current_index": progress.get('current_index', 0),
            "total_count": progress.get('total_count', 0),
            "samples_saved": len(samples),
            "successful_samples": len([s for s in samples if s.get('success', False)]),
            "last_update": progress.get('timestamp', 'Unknown'),
            "processed_nodes": self.get_processed_nodes()
        }
    
    def merge_and_export(self, output_file: str, min_reward: float = 0.0):
        """
        Merge all samples and export them to the final file.
        
        Args:
            output_file: output file path
            min_reward: minimum reward threshold (filters low-quality samples)
        """
        samples = self.load_samples()
        
        # Keep successful samples above the reward threshold
        filtered_samples = [
            s for s in samples
            if s.get('success', False) and s.get('reward', 0) >= min_reward
        ]
        
        # Export
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        export_data = {
            "metadata": {
                "session_name": self.session_name,
                "total_samples_generated": len(samples),
                "samples_exported": len(filtered_samples),
                "min_reward_threshold": min_reward,
                "export_time": datetime.now().isoformat()
            },
            "samples": filtered_samples
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Exported {len(filtered_samples)}/{len(samples)} samples to {output_file}")
        
        return filtered_samples
    
    def cleanup_checkpoint(self):
        """
        Remove checkpoint files (optional, after the job finishes).
        """
        if self.samples_file.exists():
            self.samples_file.unlink()
        if self.progress_file.exists():
            self.progress_file.unlink()
        # Keep metadata as a record


def create_checkpoint_manager(
    output_dir: str,
    resume_from: Optional[str] = None
) -> CheckpointManager:
    """
    Convenience helper: create a CheckpointManager.
    
    Args:
        output_dir: output directory
        resume_from: session name to resume (None creates a new session)
    
    Returns:
        a CheckpointManager instance
    """
    checkpoint_dir = Path(output_dir) / "checkpoints"
    
    if resume_from:
        manager = CheckpointManager(str(checkpoint_dir), session_name=resume_from)
        if manager.should_resume():
            info = manager.get_resume_info()
            print(f"\n{'='*60}")
            print(f"Resuming previous session: {resume_from}")
            print(f"{'='*60}")
            print(f"Samples processed: {info['samples_saved']}")
            print(f"Successful samples: {info['successful_samples']}")
            print(f"Progress: {info['current_index']}/{info['total_count']}")
            print(f"Last update: {info['last_update']}")
            print(f"{'='*60}\n")
        else:
            print(f"Warning: session {resume_from} does not exist, creating a new session")
    else:
        manager = CheckpointManager(str(checkpoint_dir))
        print(f"\nCreated new session: {manager.session_name}")
    
    return manager


if __name__ == "__main__":
    # Checkpoint/resume smoke test
    print("="*60)
    print("Testing the checkpoint manager")
    print("="*60)
    
    # Create the manager
    manager = CheckpointManager("/tmp/test_checkpoints", session_name="test_session")
    
    # Save a few mock samples
    print("\n1. Saving samples...")
    for i in range(5):
        sample = {
            "sample_id": i,
            "start_node": f"Entity{i}@E1",
            "dialogue": [("Q?", "A!")],
            "reward": 0.5 + i * 0.1
        }
        manager.save_sample(sample, success=True)
        print(f"  Saved sample {i}")
    
    # Save progress
    print("\n2. Saving progress...")
    manager.save_progress(
        current_index=5,
        total_count=10,
        processed_nodes=[f"Entity{i}@E1" for i in range(5)]
    )
    
    # Check whether we can resume
    print("\n3. Checking resume info...")
    if manager.should_resume():
        info = manager.get_resume_info()
        print(f"  Can resume: {info['can_resume']}")
        print(f"  Processed: {info['current_index']}/{info['total_count']}")
        print(f"  Successful samples: {info['successful_samples']}")
    
    # Load samples
    print("\n4. Loading all samples...")
    samples = manager.load_samples()
    print(f"  Loaded {len(samples)} samples")
    
    # Export
    print("\n5. Exporting final results...")
    manager.merge_and_export("/tmp/test_output.json", min_reward=0.6)
    
    print("\n✓ Test complete!")

