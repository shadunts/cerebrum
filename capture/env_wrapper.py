import sys
from pathlib import Path
from typing import Optional, Tuple
import numpy as np


class PushTEnv:
    
    def __init__(
        self,
        use_real: bool = False,
        repo_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
    ):
        self.use_real = use_real
        self.env = None
        self.policy = None
        self.action_space = None
        self.checkpoint = None
        
        if use_real:
            self._init_real(repo_path, checkpoint_path)
        else:
            self._init_mock()
    
    def _init_mock(self):
        self.env = MockPushTEnv()
        self.action_space = type('ActionSpace', (), {
            'sample': lambda self: np.random.uniform(-1, 1, size=2)
        })()
    
    def _init_real(self, repo_path: str, checkpoint_path: str):
        if not repo_path:
            raise ValueError("repo_path required when use_real=True")
        
        try:
            sys.path.insert(0, repo_path)
            from diffusion_policy.diffusion_policy.env.pusht.pusht_env import PushTEnv as DiffusionPushTEnv
        except ImportError as e:
            raise ImportError(
                f"Could not import diffusion_policy from {repo_path}. "
                f"Make sure the repo is cloned and dm_control is installed.\n{e}"
            )
        
        self.env = DiffusionPushTEnv()
        self.action_space = self.env.action_space
        
        if checkpoint_path:
            self._load_checkpoint(checkpoint_path, repo_path)
    
    def _load_checkpoint(self, checkpoint_path: str, repo_path: str):
        try:
            import torch
            
            ckpt = torch.load(checkpoint_path, map_location='cpu')
            print(f"Loaded checkpoint from {checkpoint_path}")
            print(f"Checkpoint keys: {ckpt.keys() if isinstance(ckpt, dict) else type(ckpt)}")
            
            self.checkpoint = ckpt
        except Exception as e:
            print(f"Warning: Could not load checkpoint: {e}")
            self.checkpoint = None
    
    def reset(self):
        obs = self.env.reset()
        self.obs = obs
        return obs, {}
    
    def step(self, action):
        result = self.env.step(action)
        
        if len(result) == 4:
            obs, reward, done, info = result
            return obs, reward, done, False, info
        elif len(result) == 5:
            return result
        else:
            return result + (False,) if len(result) == 4 else result
    
    def close(self):
        if hasattr(self.env, 'close'):
            self.env.close()


class MockPushTEnv:
    
    def __init__(self):
        self.step_count = 0
        self.max_steps = 50
        
        self.goal = np.random.uniform([0.0, 0.0], [0.5, 0.5])
        self.agent_pos = np.array([0.25, 0.25])
        self.block_pos = np.array([0.2, 0.2])
    
    def reset(self):
        self.step_count = 0
        self.goal = np.random.uniform([0.0, 0.0], [0.5, 0.5])
        self.agent_pos = np.array([0.25, 0.25])
        self.block_pos = np.array([0.2, 0.2])
        return self._get_obs(), {}
    
    def step(self, action):
        self.step_count += 1
        
        self.agent_pos += action * 0.01
        
        self.block_pos = 0.9 * self.block_pos + 0.1 * self.agent_pos
        
        reward = -np.linalg.norm(self.block_pos - self.goal)
        
        done = self.step_count >= self.max_steps
        success = np.linalg.norm(self.block_pos - self.goal) < 0.05
        
        obs = self._get_obs()
        return obs, reward, done, False, {'success': success}
    
    def _get_obs(self):
        return {
            'agent_pos': self.agent_pos.copy(),
            'goal_pos': self.goal.copy(),
            'state': np.concatenate([
                self.block_pos,
                np.zeros(2),
                self.goal,
                self.agent_pos,
            ]),
        }
