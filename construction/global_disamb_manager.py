#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Global disambiguation cache manager.

Features:
1. Maintains a disambiguation cache shared across videos and runs
2. Automatic loading and saving
3. Supports manual clearing and reset
"""

import json
import fcntl
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime


class GlobalDisambCache:
    """Global disambiguation cache manager."""
    
    def __init__(self, cache_file: Path = None):
        """
        Initialize the global disambiguation cache.
        
        Args:
            cache_file: Cache file path; defaults to outputs/global/disamb_cache.json
        """
        if cache_file is None:
            cache_file = Path(__file__).parent / "outputs" / "global" / "disamb_cache.json"
        
        self.cache_file = Path(cache_file)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        
        self.entity_cache: Dict[str, str] = {}
        self.relation_cache: Dict[str, str] = {}
        self.metadata = {
            "created": None,
            "last_updated": None,
            "total_entity_mappings": 0,
            "total_relation_mappings": 0,
            "videos_processed": [],
        }
        
        self.load()
    
    def load(self) -> bool:
        """
        Load the cache from file.
        
        Returns:
            True if loaded successfully, False if file doesn't exist
        """
        if not self.cache_file.exists():
            print(f"ℹ️  Global disambiguation cache not found, creating a new one: {self.cache_file}")
            self.metadata["created"] = datetime.now().isoformat()
            return False
        
        try:
            with self.cache_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
            
            self.entity_cache = data.get("entity_cache", {})
            self.relation_cache = data.get("relation_cache", {})
            self.metadata = data.get("metadata", self.metadata)
            
            print(f"✓ Loaded global disambiguation cache: {self.cache_file}")
            print(f"  Entity mappings: {len(self.entity_cache)}")
            print(f"  Relation mappings: {len(self.relation_cache)}")
            if self.metadata.get("last_updated"):
                print(f"  Last updated: {self.metadata['last_updated']}")
            if self.metadata.get("videos_processed"):
                print(f"  Videos processed: {len(self.metadata['videos_processed'])}")
            
            return True
        except Exception as e:
            print(f"⚠️  Failed to load global disambiguation cache: {e}")
            return False
    
    def save(self, video_id: Optional[str] = None):
        """
        Save the cache to file (protected by a file lock against concurrent writes).
        
        Args:
            video_id: ID of the video currently being processed (for bookkeeping)
        """
        # 🔒 Acquire file lock (prevents cache loss from concurrent writes)
        lock_file = self.cache_file.parent / ".cache_lock"
        with open(lock_file, "w") as lock_fd:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)  # exclusive lock
            
            try:
                # 📖 Re-read the latest cache (it may have been updated by another process)
                if self.cache_file.exists():
                    try:
                        with self.cache_file.open("r", encoding="utf-8") as f:
                            latest_data = json.load(f)
                        
                        # 🔄 Merge with the latest cache (this process's updates take priority)
                        latest_entity_cache = latest_data.get("entity_cache", {})
                        latest_relation_cache = latest_data.get("relation_cache", {})
                        latest_metadata = latest_data.get("metadata", self.metadata)
                        
                        # Merge caches: this process's mappings win (they are the newest)
                        latest_entity_cache.update(self.entity_cache)
                        latest_relation_cache.update(self.relation_cache)
                        
                        self.entity_cache = latest_entity_cache
                        self.relation_cache = latest_relation_cache
                        
                        # Merge the list of processed videos
                        if "videos_processed" in latest_metadata:
                            existing_videos = set(latest_metadata["videos_processed"])
                            if "videos_processed" in self.metadata:
                                existing_videos.update(self.metadata["videos_processed"])
                            self.metadata["videos_processed"] = list(existing_videos)
                        
                    except Exception as e:
                        print(f"  ⚠️  Failed to read latest cache: {e}; saving current cache directly")
                
                # Update metadata
                self.metadata["last_updated"] = datetime.now().isoformat()
                self.metadata["total_entity_mappings"] = len(self.entity_cache)
                self.metadata["total_relation_mappings"] = len(self.relation_cache)
                
                if video_id and video_id not in self.metadata.get("videos_processed", []):
                    if "videos_processed" not in self.metadata:
                        self.metadata["videos_processed"] = []
                    self.metadata["videos_processed"].append(video_id)
                
                data = {
                    "entity_cache": self.entity_cache,
                    "relation_cache": self.relation_cache,
                    "metadata": self.metadata,
                }
                
                # 💾 Atomic write (write to a temp file, then rename)
                temp_file = self.cache_file.with_suffix(".tmp")
                with temp_file.open("w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                temp_file.replace(self.cache_file)
                
            except Exception as e:
                print(f"⚠️  Failed to save global disambiguation cache: {e}")
                temp_file = self.cache_file.with_suffix(".tmp")
                if temp_file.exists():
                    temp_file.unlink()
            
            finally:
                # 🔓 Release lock
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
    
    def update_from_local(self, 
                         entity_cache: Dict[str, str], 
                         relation_cache: Dict[str, str]):
        """
        Update the global cache from a local (per-run) cache.
        
        Args:
            entity_cache: Entity cache from this run
            relation_cache: Relation cache from this run
        """
        # Merge caches (local wins, since it is the newest)
        self.entity_cache.update(entity_cache)
        self.relation_cache.update(relation_cache)
    
    def clear(self):
        """Clear the cache."""
        self.entity_cache.clear()
        self.relation_cache.clear()
        self.metadata = {
            "created": datetime.now().isoformat(),
            "last_updated": None,
            "total_entity_mappings": 0,
            "total_relation_mappings": 0,
            "videos_processed": [],
        }
        self.save()
        print(f"✓ Global disambiguation cache cleared")
    
    def get_stats(self) -> Dict:
        """Return cache statistics."""
        return {
            "entity_mappings": len(self.entity_cache),
            "relation_mappings": len(self.relation_cache),
            "videos_processed": len(self.metadata.get("videos_processed", [])),
            "last_updated": self.metadata.get("last_updated"),
            "created": self.metadata.get("created"),
        }


def load_global_cache(cache_file: Path = None) -> GlobalDisambCache:
    """
    Convenience function: load the global disambiguation cache.
    
    Args:
        cache_file: Cache file path
    
    Returns:
        GlobalDisambCache instance
    """
    return GlobalDisambCache(cache_file)


def clear_global_cache(cache_file: Path = None):
    """
    Convenience function: clear the global disambiguation cache.
    
    Args:
        cache_file: Cache file path
    """
    cache = GlobalDisambCache(cache_file)
    cache.clear()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Global disambiguation cache management tool")
    parser.add_argument("--cache-file", help="Cache file path")
    parser.add_argument("--clear", action="store_true", help="Clear the cache")
    parser.add_argument("--stats", action="store_true", help="Show statistics")
    args = parser.parse_args()
    
    cache = GlobalDisambCache(Path(args.cache_file) if args.cache_file else None)
    
    if args.clear:
        cache.clear()
    elif args.stats:
        stats = cache.get_stats()
        print("\n" + "="*50)
        print("Global disambiguation cache statistics")
        print("="*50)
        print(f"Entity mappings: {stats['entity_mappings']}")
        print(f"Relation mappings: {stats['relation_mappings']}")
        print(f"Videos processed: {stats['videos_processed']}")
        print(f"Created: {stats['created']}")
        print(f"Last updated: {stats['last_updated']}")
        print("="*50 + "\n")
    else:
        print("Use --stats to show statistics, or --clear to clear the cache")

