import time
from typing import Optional, Tuple
import numpy as np
from pathlib import Path

from .base_logger import BaseLogger
from .metrics import SimMetrics


class PushTLogger(BaseLogger):
    
    def __init__(
        self,
        output_dir: str,
        episode_id: int = 0,
        capture_frames: bool = True,
        frame_resolution: Tuple[int, int] = (128, 128),
    ):
        super().__init__(output_dir, episode_id, capture_frames, frame_interval=1)
        self.frame_resolution = frame_resolution
        self.cumulative_reward = 0.0
        self.step_times = []
    
    def step(self, obs, action, reward, done, info: dict = None) -> None:
        if info:
            agent_pos = info.get('pos_agent', [0.0, 0.0])
            goal_pos = info.get('goal_pose', [0.0, 0.0, 0.0])[:2]
            block_pos = info.get('block_pose', [0.0, 0.0, 0.0])[:2]
        else:
            agent_pos = [0.0, 0.0]
            goal_pos = [0.0, 0.0]
            block_pos = [0.0, 0.0]
        
        agent_pos = np.asarray(agent_pos, dtype=np.float32)
        goal_pos = np.asarray(goal_pos, dtype=np.float32)
        block_pos = np.asarray(block_pos, dtype=np.float32)
        distance = float(np.linalg.norm(block_pos - goal_pos))
        
        action_mag = float(np.linalg.norm(action)) if action is not None else 0.0
        self.cumulative_reward += reward
        
        metric = SimMetrics(
            step_num=self.step_count,
            timestamp=time.time(),
            sim_time=0.0,
            agent_pos=agent_pos.tolist(),
            goal_pos=goal_pos.tolist(),
            distance_to_goal=distance,
            action=action.tolist() if action is not None else [0.0, 0.0],
            action_magnitude=action_mag,
            reward=float(reward),
            cumulative_reward=self.cumulative_reward,
            episode_done=bool(done),
            success=False,
        )
        
        self.metrics_buffer.add(metric)
        
        if self.capture_frames and (self.step_count % self.frame_interval == 0):
            frame = self.capture_frame(obs)
            if frame is not None:
                self._save_frame(frame, self.step_count)
        
        self.step_count += 1
    
    def compute_metrics(self, obs: dict, action: np.ndarray, reward: float, done: bool) -> SimMetrics:
        return SimMetrics(
            step_num=0,
            timestamp=time.time(),
            sim_time=0.0,
            agent_pos=[0.0, 0.0],
            goal_pos=[0.0, 0.0],
            distance_to_goal=0.0,
            action=[0.0, 0.0],
            action_magnitude=0.0,
            reward=0.0,
            cumulative_reward=0.0,
            episode_done=False,
            success=False,
        )
    
    def capture_frame(self, obs: dict) -> Optional[np.ndarray]:
        if isinstance(obs, dict) and 'image' in obs:
            img = obs['image']
            
            if img.dtype != np.uint8:
                if img.max() <= 1.0:
                    img = (img * 255).astype(np.uint8)
                else:
                    img = np.clip(img, 0, 255).astype(np.uint8)
            
            if img.shape[:2] != self.frame_resolution:
                try:
                    from PIL import Image
                    pil_img = Image.fromarray(img)
                    pil_img = pil_img.resize(self.frame_resolution[::-1], Image.LANCZOS)
                    img = np.array(pil_img)
                except ImportError:
                    pass
            
            return img
        
        return None


def run_pusht_capture(
    num_episodes: int = 5,
    output_dir: str = "data/recordings",
    use_vision: bool = False,
    max_steps: int = 500,
):
    try:
        from diffusion_policy.diffusion_policy.env.pusht.pusht_env import PushTEnv
    except ImportError:
        print("ERROR: diffusion_policy not installed. Install with:")
        print("  pip install git+https://github.com/real-stanford/diffusion_policy.git")
        return
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"Capturing {num_episodes} Push-T episodes...")
    
    for ep_id in range(num_episodes):
        print(f"\n[Episode {ep_id}] Starting...")
        
        env = PushTEnv(
            render_mode=None,
            render_size=128 if use_vision else None,
        )
        
        logger = PushTLogger(
            output_dir=output_dir,
            episode_id=ep_id,
            capture_frames=use_vision,
            frame_resolution=(128, 128),
        )
        
        obs, info = env.reset()
        episode_success = False
        
        for step in range(max_steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            logger.step(obs, action, reward, done, info)
            
            if done:
                episode_success = info.get('success', False)
                break
        
        logger.finish_episode(success=episode_success)
        env.close()
        
        print(f"[Episode {ep_id}] Complete. Success: {episode_success}")
    
    print(f"\nAll episodes saved to {output_dir}")
