from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional
import numpy as np

from .metrics import SimMetrics, MetricsBuffer


class BaseLogger(ABC):

    def __init__(
            self,
            output_dir: str,
            episode_id: int = 0,
            capture_frames: bool = True,
            frame_interval: int = 1,
    ):
        self.output_dir = Path(output_dir)
        self.episode_id = episode_id
        self.capture_frames = capture_frames
        self.frame_interval = frame_interval

        self.episode_dir = self.output_dir / f"episode_{episode_id:05d}"
        self.episode_dir.mkdir(parents=True, exist_ok=True)

        if self.capture_frames:
            self.frames_dir = self.episode_dir / "frames"
            self.frames_dir.mkdir(exist_ok=True)

        self.metrics_buffer = MetricsBuffer(episode_id)
        self.step_count = 0

    @abstractmethod
    def compute_metrics(self, obs, action, reward, done) -> SimMetrics:
        pass

    @abstractmethod
    def capture_frame(self, obs) -> Optional[np.ndarray]:
        pass

    def step(self, obs, action, reward, done, info: dict = None) -> None:
        metric = self.compute_metrics(obs, action, reward, done)
        self.metrics_buffer.add(metric)

        if self.capture_frames and (self.step_count % self.frame_interval == 0):
            frame = self.capture_frame(obs)
            if frame is not None:
                self._save_frame(frame, self.step_count)

        self.step_count += 1

    def _save_frame(self, frame: np.ndarray, step_num: int) -> None:
        try:
            from PIL import Image
        except ImportError:
            print("WARNING: PIL not available, skipping frame save")
            return

        if frame.dtype != np.uint8:
            if frame.max() <= 1.0:
                frame = (frame * 255).astype(np.uint8)
            else:
                frame = np.clip(frame, 0, 255).astype(np.uint8)

        frame_path = self.frames_dir / f"frame_{step_num:06d}.jpg"
        img = Image.fromarray(frame)
        img.save(frame_path, quality=85)

    def finish_episode(self, success: bool = False) -> None:
        if self.metrics_buffer.metrics:
            self.metrics_buffer.metrics[-1].success = success

        metrics_path = self.episode_dir / "metrics.json"
        self.metrics_buffer.save_to_json(str(metrics_path))

        summary = self.metrics_buffer.summary()
        print(f"\n[Episode {self.episode_id}] {summary}")

    def get_summary(self) -> dict:
        return self.metrics_buffer.summary()
