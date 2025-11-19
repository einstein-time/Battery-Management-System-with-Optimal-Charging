"""
Logging utilities for training and evaluation.

Supports multiple logging backends:
- Console logging
- TensorBoard
- Weights & Biases
"""

import numpy as np
from typing import Dict, Any, Optional
from pathlib import Path
import json
from datetime import datetime


class Logger:
    """Base logger class for console logging."""

    def __init__(self, log_dir: Optional[str] = None):
        """
        Initialize logger.

        Args:
            log_dir: Directory for log files
        """
        self.log_dir = Path(log_dir) if log_dir else None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)

        self.metrics = {}
        self.step = 0

    def log(self, key: str, value: Any, step: Optional[int] = None):
        """
        Log a metric.

        Args:
            key: Metric name
            value: Metric value
            step: Training step
        """
        if step is None:
            step = self.step

        if key not in self.metrics:
            self.metrics[key] = {'steps': [], 'values': []}

        self.metrics[key]['steps'].append(step)
        self.metrics[key]['values'].append(value)

    def log_dict(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """
        Log multiple metrics.

        Args:
            metrics: Dictionary of metrics
            step: Training step
        """
        for key, value in metrics.items():
            self.log(key, value, step)

    def print(self, message: str):
        """Print message to console."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] {message}")

    def save(self, filename: str = 'metrics.json'):
        """Save metrics to JSON file."""
        if self.log_dir is None:
            return

        filepath = self.log_dir / filename

        # Convert numpy arrays to lists
        metrics_serializable = {}
        for key, data in self.metrics.items():
            metrics_serializable[key] = {
                'steps': [int(s) for s in data['steps']],
                'values': [float(v) if isinstance(v, (int, float, np.number)) else str(v)
                          for v in data['values']]
            }

        with open(filepath, 'w') as f:
            json.dump(metrics_serializable, f, indent=2)

    def increment_step(self):
        """Increment step counter."""
        self.step += 1


class TensorBoardLogger(Logger):
    """TensorBoard logger."""

    def __init__(self, log_dir: str):
        """
        Initialize TensorBoard logger.

        Args:
            log_dir: Directory for TensorBoard logs
        """
        super().__init__(log_dir)

        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=str(self.log_dir))
            self.tensorboard_available = True
        except ImportError:
            print("TensorBoard not available. Falling back to console logging.")
            self.tensorboard_available = False

    def log(self, key: str, value: Any, step: Optional[int] = None):
        """Log to TensorBoard."""
        super().log(key, value, step)

        if self.tensorboard_available:
            if step is None:
                step = self.step

            if isinstance(value, (int, float, np.number)):
                self.writer.add_scalar(key, value, step)

    def close(self):
        """Close TensorBoard writer."""
        if self.tensorboard_available:
            self.writer.close()


class WandbLogger(Logger):
    """Weights & Biases logger."""

    def __init__(
        self,
        project: str,
        entity: Optional[str] = None,
        name: Optional[str] = None,
        config: Optional[Dict] = None
    ):
        """
        Initialize Weights & Biases logger.

        Args:
            project: W&B project name
            entity: W&B entity (username or team)
            name: Run name
            config: Configuration dictionary
        """
        super().__init__()

        try:
            import wandb
            self.wandb = wandb
            self.wandb.init(
                project=project,
                entity=entity,
                name=name,
                config=config
            )
            self.wandb_available = True
        except ImportError:
            print("Weights & Biases not available. Falling back to console logging.")
            self.wandb_available = False

    def log(self, key: str, value: Any, step: Optional[int] = None):
        """Log to W&B."""
        super().log(key, value, step)

        if self.wandb_available:
            self.wandb.log({key: value}, step=step if step else self.step)

    def log_dict(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """Log dictionary to W&B."""
        super().log_dict(metrics, step)

        if self.wandb_available:
            self.wandb.log(metrics, step=step if step else self.step)

    def finish(self):
        """Finish W&B run."""
        if self.wandb_available:
            self.wandb.finish()
