import time
import numpy as np
from typing import Generator, Tuple, Dict, Any

from capture import PushTEnv, PushTLogger
from capture.metrics import SimMetrics


class LiveRecorder:
    
    def __init__(
        self,
        use_real: bool = True,
        repo_path: str = None,
        checkpoint_path: str = None,
        max_steps: int = 500,
    ):
        self.env = PushTEnv(
            use_real=use_real,
            repo_path=repo_path,
            checkpoint_path=checkpoint_path,
        )
        self.max_steps = max_steps
        self.episode_step = 0
        self.cumulative_reward = 0.0
        self.obs = None
        self.is_running = False
    
    def reset(self) -> None:
        self.obs, _ = self.env.reset()
        self.episode_step = 0
        self.cumulative_reward = 0.0
        self.is_running = True
    
    def step(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        if not self.is_running:
            return None, None
        
        action = self.env.action_space.sample()
        
        step_start = time.time()
        self.obs, reward, done, _, info = self.env.step(action)
        step_time = time.time() - step_start
        
        self.cumulative_reward += reward
        
        if isinstance(self.obs, dict):
            agent_pos = self.obs.get('agent_pos', [0.0, 0.0])
            goal_pos = self.obs.get('goal_pos', [0.0, 0.0])
        else:
            agent_pos = [0.0, 0.0]
            goal_pos = [0.0, 0.0]
        
        agent_pos = np.asarray(agent_pos, dtype=np.float32)
        goal_pos = np.asarray(goal_pos, dtype=np.float32)
        distance = float(np.linalg.norm(agent_pos - goal_pos))
        
        frame = None
        if isinstance(self.obs, dict) and 'image' in self.obs:
            frame = self.obs['image']
            if frame.dtype != np.uint8:
                if frame.max() <= 1.0:
                    frame = (frame * 255).astype(np.uint8)
                else:
                    frame = np.clip(frame, 0, 255).astype(np.uint8)
        
        metrics = {
            'step': self.episode_step,
            'reward': float(reward),
            'cumulative_reward': self.cumulative_reward,
            'distance_to_goal': distance,
            'agent_pos': agent_pos.tolist(),
            'goal_pos': goal_pos.tolist(),
            'action_magnitude': float(np.linalg.norm(action)),
            'step_time_ms': step_time * 1000,
            'done': bool(done),
            'success': info.get('success', False),
        }
        
        self.episode_step += 1
        
        if done or self.episode_step >= self.max_steps:
            self.is_running = False
        
        return frame, metrics
    
    def stream_episode(self) -> Generator[Tuple[np.ndarray, Dict], None, None]:
        self.reset()
        
        while self.is_running:
            frame, metrics = self.step()
            if frame is not None:
                yield frame, metrics
    
    def close(self) -> None:
        self.env.close()
