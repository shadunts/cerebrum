import json
from pathlib import Path
from typing import Optional, List, Dict
import numpy as np
from PIL import Image
import base64
import io


class EpisodePlayer:
    
    def __init__(self, recording_dir: str):
        self.recording_dir = Path(recording_dir)
        self.episodes = self._scan_episodes()
        self.current_episode = None
        self.current_frame = 0
    
    def _scan_episodes(self) -> List[Dict]:
        episodes = []
        episode_dirs = sorted(self.recording_dir.glob("episode_*"))
        
        for ep_dir in episode_dirs:
            metrics_file = ep_dir / "metrics.json"
            if metrics_file.exists():
                with open(metrics_file) as f:
                    metrics = json.load(f)
                episodes.append({
                    'path': str(ep_dir),
                    'id': ep_dir.name,
                    'total_reward': metrics.get('cumulative_reward', 0),
                    'steps': metrics.get('total_steps', 0),
                    'success': metrics.get('success', False),
                })
        
        return episodes
    
    def list_episodes(self) -> List[Dict]:
        return self.episodes
    
    def load_episode(self, episode_id: int) -> bool:
        if episode_id < 0 or episode_id >= len(self.episodes):
            return False
        
        self.current_episode = self.episodes[episode_id]
        self.current_frame = 0
        
        ep_path = Path(self.current_episode['path'])
        
        metrics_file = ep_path / "metrics.json"
        with open(metrics_file) as f:
            self._cached_metrics = json.load(f)

        frame_dir = ep_path / "frames"
        
        self._cached_frame_files = sorted(frame_dir.glob("frame_*.png"))
        self._frame_b64_cache = {}
        
        print(f"Loaded {len(self._cached_frame_files)} frames for episode {episode_id}")
        return True
    
    def get_frame(self) -> Optional[Dict]:
        if self.current_episode is None:
            return None
        
        if not hasattr(self, '_cached_frame_files') or self.current_frame >= len(self._cached_frame_files):
            return None
        
        frame_file = self._cached_frame_files[self.current_frame]
        
        if self.current_frame not in self._frame_b64_cache:
            img = Image.open(frame_file)
            img.thumbnail((384, 288), Image.Resampling.LANCZOS)
            img_bytes = io.BytesIO()
            img.convert('RGB').save(img_bytes, format='JPEG', quality=70, optimize=True)
            frame_b64 = "data:image/jpeg;base64," + base64.b64encode(img_bytes.getvalue()).decode()
            self._frame_b64_cache[self.current_frame] = frame_b64
        
        frame_b64 = self._frame_b64_cache[self.current_frame]
        
        metrics = {
            'step': self.current_frame,
            'total_steps': self._cached_metrics.get('total_steps', 0),
            'reward': self._cached_metrics.get('mean_reward', 0),
            'cumulative_reward': self._cached_metrics.get('cumulative_reward', 0),
            'distance_to_goal': self._cached_metrics.get('final_distance', 0),
            'success': self._cached_metrics.get('success', False),
        }
        
        return {
            'frame': frame_b64,
            'metrics': metrics,
            'episode_id': self.current_episode['id'],
        }
    
    def next_frame(self) -> bool:
        if self.current_episode is None:
            return False
        
        self.current_frame += 1
        return self.get_frame() is not None
    
    def reset(self):
        self.current_frame = 0