import json
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any
import numpy as np


@dataclass
class SimMetrics:

    step_num: int
    timestamp: float
    sim_time: float

    agent_pos: list
    goal_pos: list
    distance_to_goal: float
    action: list
    action_magnitude: float

    reward: float
    cumulative_reward: float
    episode_done: bool
    success: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for key in ['agent_pos', 'goal_pos', 'action']:
            if isinstance(d[key], np.ndarray):
                d[key] = d[key].tolist()
        d['episode_done'] = bool(d['episode_done'])
        d['success'] = bool(d['success'])
        return d

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'SimMetrics':
        return SimMetrics(**data)


class MetricsBuffer:

    def __init__(self, episode_id: int):
        self.episode_id = episode_id
        self.metrics: list[SimMetrics] = []
        self.episode_start_time = time.time()
        self.cumulative_reward = 0.0

    def add(self, metric: SimMetrics) -> None:
        self.metrics.append(metric)
        self.cumulative_reward += metric.reward

    def save_to_json(self, filepath: str) -> None:
        data = {
            'episode_id': self.episode_id,
            'episode_duration': time.time() - self.episode_start_time,
            'total_steps': len(self.metrics),
            'cumulative_reward': self.cumulative_reward,
            'success': bool(self.metrics[-1].success) if self.metrics else False,
            'timesteps': [m.to_dict() for m in self.metrics]
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def load_from_json(filepath: str) -> 'MetricsBuffer':
        with open(filepath, 'r') as f:
            data = json.load(f)

        buf = MetricsBuffer(data['episode_id'])
        for ts_data in data['timesteps']:
            buf.add(SimMetrics.from_dict(ts_data))
        return buf

    def summary(self) -> Dict[str, Any]:
        if not self.metrics:
            return {}

        rewards = [m.reward for m in self.metrics]
        distances = [m.distance_to_goal for m in self.metrics]
        sim_times = [m.sim_time for m in self.metrics]

        return {
            'episode_id': self.episode_id,
            'total_steps': len(self.metrics),
            'total_reward': self.cumulative_reward,
            'mean_reward': np.mean(rewards),
            'min_distance': np.min(distances),
            'final_distance': distances[-1],
            'mean_sim_step_time_ms': np.mean(sim_times) * 1000,
            'max_sim_step_time_ms': np.max(sim_times) * 1000,
            'success': self.metrics[-1].success,
        }
