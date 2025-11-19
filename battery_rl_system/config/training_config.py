"""
Training and evaluation configuration.

This module contains configurations for:
- Training loops and schedules
- Curriculum learning
- Hyperparameter tuning
- Evaluation protocols
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import numpy as np


@dataclass
class TrainingConfig:
    """Configuration for training RL agents."""

    # Training duration
    total_timesteps: int = 1000000
    max_episodes: Optional[int] = None

    # Episode parameters
    max_episode_steps: int = 1000

    # Curriculum learning
    use_curriculum: bool = True
    curriculum_stages: List[Dict[str, Any]] = field(default_factory=lambda: [
        {'name': 'easy', 'timesteps': 200000, 'target_soc_range': (0.7, 0.8), 'soh_range': (0.95, 1.0)},
        {'name': 'medium', 'timesteps': 300000, 'target_soc_range': (0.6, 0.9), 'soh_range': (0.85, 1.0)},
        {'name': 'hard', 'timesteps': 500000, 'target_soc_range': (0.5, 0.95), 'soh_range': (0.7, 1.0)},
    ])

    # Multi-objective reward weights
    reward_weights: Dict[str, float] = field(default_factory=lambda: {
        'progress': 1.0,
        'efficiency': 0.5,
        'degradation': 2.0,
        'safety': 10.0,
        'cost': 0.3,
        'time': 0.1,
    })

    # Adaptive reward weighting
    adaptive_rewards: bool = True
    reward_weight_adaptation_rate: float = 0.01

    # Parallel environments
    num_envs: int = 1  # Number of parallel environments
    use_multiprocessing: bool = False

    # Distributed training
    distributed: bool = False
    world_size: int = 1
    rank: int = 0

    # Optimization
    optimizer: str = 'adam'  # 'adam', 'sgd', 'rmsprop'
    weight_decay: float = 0.0
    lr_schedule: str = 'constant'  # 'constant', 'linear', 'exponential', 'cosine'
    lr_decay_rate: float = 0.99

    # Regularization
    dropout: float = 0.0
    layer_norm: bool = False
    spectral_norm: bool = False

    # Early stopping
    use_early_stopping: bool = True
    patience: int = 50  # Evaluate N times without improvement before stopping
    min_delta: float = 0.01  # Minimum improvement to reset patience

    # Checkpointing
    save_best_only: bool = True
    save_freq: int = 10000

    # Logging and monitoring
    use_tensorboard: bool = True
    use_wandb: bool = False
    wandb_project: Optional[str] = 'battery-rl'
    wandb_entity: Optional[str] = None
    log_interval: int = 100

    # Reproducibility
    seed: int = 42
    deterministic: bool = True

    # Debug
    debug: bool = False
    profile: bool = False


@dataclass
class EvaluationConfig:
    """Configuration for evaluation."""

    # Evaluation episodes
    num_eval_episodes: int = 10

    # Test scenarios
    test_scenarios: List[Dict[str, Any]] = field(default_factory=lambda: [
        {'name': 'fast_charge', 'initial_soc': 0.2, 'target_soc': 0.8, 'time_limit': 3600},
        {'name': 'top_up', 'initial_soc': 0.6, 'target_soc': 0.9, 'time_limit': 1800},
        {'name': 'deep_charge', 'initial_soc': 0.1, 'target_soc': 0.95, 'time_limit': 5400},
        {'name': 'aged_battery', 'initial_soc': 0.3, 'target_soc': 0.8, 'initial_soh': 0.75, 'time_limit': 3600},
    ])

    # Metrics to compute
    compute_metrics: List[str] = field(default_factory=lambda: [
        'success_rate',
        'average_reward',
        'charging_time',
        'energy_efficiency',
        'degradation_rate',
        'safety_violations',
        'cost',
    ])

    # SOC estimation evaluation
    eval_soc_estimation: bool = True
    soc_estimation_metrics: List[str] = field(default_factory=lambda: ['rmse', 'mae', 'max_error'])

    # SOH prediction evaluation
    eval_soh_prediction: bool = True
    soh_prediction_metrics: List[str] = field(default_factory=lambda: ['rmse', 'mae', 'r2_score'])

    # Visualization
    generate_plots: bool = True
    plot_trajectories: bool = True
    plot_distributions: bool = True

    # Comparison
    compare_algorithms: bool = True
    baseline_algorithms: List[str] = field(default_factory=lambda: ['constant_current', 'constant_voltage'])

    # Output
    save_results: bool = True
    results_dir: str = './results'


@dataclass
class HyperparameterTuningConfig:
    """Configuration for hyperparameter tuning using Optuna."""

    # Tuning method
    study_name: str = 'battery_rl_tuning'
    n_trials: int = 100
    n_jobs: int = 1  # Parallel trials
    timeout: Optional[float] = None  # seconds

    # Objective
    optimization_direction: str = 'maximize'  # 'maximize' or 'minimize'
    optimization_metric: str = 'average_reward'

    # Sampler
    sampler: str = 'tpe'  # 'tpe', 'random', 'grid', 'cmaes'

    # Pruner (early stopping for trials)
    use_pruner: bool = True
    pruner: str = 'median'  # 'median', 'hyperband', 'percentile'

    # Search space (hyperparameters to tune)
    search_space: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        'learning_rate': {'type': 'loguniform', 'low': 1e-5, 'high': 1e-2},
        'gamma': {'type': 'uniform', 'low': 0.95, 'high': 0.999},
        'batch_size': {'type': 'categorical', 'choices': [64, 128, 256, 512]},
        'hidden_dims': {'type': 'categorical', 'choices': [[128, 128], [256, 256], [512, 512]]},
        'tau': {'type': 'loguniform', 'low': 0.001, 'high': 0.01},
    })

    # Trial budget (for early stopping)
    n_startup_trials: int = 10
    n_warmup_steps: int = 5

    # Storage
    storage: Optional[str] = None  # Database URL for study storage
    load_if_exists: bool = True


@dataclass
class CurriculumConfig:
    """Configuration for curriculum learning."""

    # Curriculum strategy
    strategy: str = 'progressive'  # 'progressive', 'reverse', 'mixed'

    # Stage progression
    auto_progress: bool = True
    progress_threshold: float = 0.8  # Success rate to advance to next stage
    min_episodes_per_stage: int = 100

    # Difficulty parameters
    difficulty_dimensions: List[str] = field(default_factory=lambda: [
        'target_soc_range',
        'soh_range',
        'temperature_variation',
        'price_volatility',
    ])

    # Adaptive difficulty
    adaptive_difficulty: bool = True
    difficulty_adjustment_rate: float = 0.05


@dataclass
class SOCEstimationTrainingConfig:
    """Configuration for training SOC estimation models."""

    # Model selection
    model: str = 'lstm'  # 'lstm', 'transformer', 'cnn_lstm', 'gru'

    # Architecture
    hidden_dim: int = 128
    num_layers: int = 2
    num_heads: int = 4  # For transformer
    dropout: float = 0.2

    # Training
    batch_size: int = 32
    num_epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5

    # Data
    sequence_length: int = 50  # Timesteps to look back
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15

    # Loss function
    loss_function: str = 'mse'  # 'mse', 'mae', 'huber', 'quantile'
    smoothness_penalty: float = 0.1  # Penalize jumpy predictions

    # Data augmentation
    use_augmentation: bool = True
    noise_std: float = 0.01
    time_warp: bool = True

    # Early stopping
    patience: int = 10
    min_delta: float = 0.001


@dataclass
class SOHPredictionTrainingConfig:
    """Configuration for training SOH prediction models."""

    # Model selection
    model: str = 'transformer'  # 'transformer', 'lstm', 'mlp'

    # Architecture
    hidden_dim: int = 256
    num_layers: int = 3
    num_heads: int = 8
    dropout: float = 0.1

    # Training
    batch_size: int = 16
    num_epochs: int = 150
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4

    # Data
    sequence_length: int = 100
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15

    # Loss function
    loss_function: str = 'mse'
    uncertainty_estimation: bool = True  # Predict mean and variance

    # Features
    use_cycling_features: bool = True
    use_temperature_features: bool = True
    use_voltage_features: bool = True

    # Early stopping
    patience: int = 15
    min_delta: float = 0.0005
