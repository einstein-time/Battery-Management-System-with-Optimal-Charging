"""
Reinforcement Learning algorithm configurations.

This module contains hyperparameter configurations for all RL algorithms:
- DQN (Deep Q-Network)
- DDPG (Deep Deterministic Policy Gradient)
- TD3 (Twin Delayed Deep Deterministic Policy Gradient)
- SAC (Soft Actor-Critic)
- PPO (Proximal Policy Optimization)
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DQNConfig:
    """
    Configuration for Deep Q-Network (DQN) algorithm.

    DQN is used for discrete action spaces (e.g., charging levels).
    Includes enhancements: Double DQN, Dueling architecture, Prioritized replay.
    """

    # Network architecture
    hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    activation: str = 'relu'

    # Learning parameters
    learning_rate: float = 3e-4
    gamma: float = 0.99  # Discount factor
    tau: float = 0.005  # Soft update parameter for target network

    # Replay buffer
    buffer_size: int = 1000000
    batch_size: int = 256
    priority_alpha: float = 0.6  # Prioritization exponent
    priority_beta_start: float = 0.4  # Importance sampling initial value
    priority_beta_end: float = 1.0  # Importance sampling final value

    # Exploration
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995

    # Training
    learning_starts: int = 10000  # Steps before training starts
    train_frequency: int = 4  # Train every N steps
    target_update_frequency: int = 1000  # Hard update target network

    # DQN variants
    use_double_dqn: bool = True
    use_dueling: bool = True
    use_noisy_networks: bool = False

    # Gradient clipping
    max_grad_norm: float = 10.0


@dataclass
class DDPGConfig:
    """
    Configuration for Deep Deterministic Policy Gradient (DDPG).

    DDPG is for continuous action spaces (e.g., continuous current control).
    Off-policy algorithm using actor-critic architecture.
    """

    # Network architecture
    actor_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    critic_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    activation: str = 'relu'

    # Learning parameters
    actor_learning_rate: float = 1e-4
    critic_learning_rate: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005  # Soft update parameter

    # Replay buffer
    buffer_size: int = 1000000
    batch_size: int = 256

    # Exploration noise (Ornstein-Uhlenbeck process)
    exploration_noise: float = 0.1
    noise_theta: float = 0.15  # OU process mean reversion rate
    noise_sigma: float = 0.2  # OU process volatility

    # Training
    learning_starts: int = 10000
    train_frequency: int = 1

    # Gradient clipping
    max_grad_norm: float = 10.0


@dataclass
class TD3Config:
    """
    Configuration for Twin Delayed DDPG (TD3).

    TD3 improves upon DDPG with:
    - Twin Q-networks (reduce overestimation)
    - Delayed policy updates
    - Target policy smoothing
    """

    # Network architecture
    actor_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    critic_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    activation: str = 'relu'

    # Learning parameters
    actor_learning_rate: float = 1e-4
    critic_learning_rate: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005

    # Replay buffer
    buffer_size: int = 1000000
    batch_size: int = 256

    # Exploration noise
    exploration_noise: float = 0.1
    exploration_noise_clip: float = 0.5

    # Target policy smoothing
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5

    # Delayed policy updates
    policy_delay: int = 2  # Update actor every N critic updates

    # Training
    learning_starts: int = 10000
    train_frequency: int = 1

    # Gradient clipping
    max_grad_norm: float = 10.0


@dataclass
class SACConfig:
    """
    Configuration for Soft Actor-Critic (SAC).

    SAC is a maximum entropy RL algorithm that:
    - Maximizes both reward and entropy (exploration)
    - Uses stochastic policies
    - Very stable and sample efficient
    """

    # Network architecture
    actor_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    critic_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    activation: str = 'relu'

    # Learning parameters
    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    alpha_learning_rate: float = 3e-4  # Temperature parameter learning rate
    gamma: float = 0.99
    tau: float = 0.005

    # Entropy temperature
    alpha: Optional[float] = None  # If None, auto-tune
    target_entropy: Optional[float] = None  # Target entropy for auto-tuning

    # Replay buffer
    buffer_size: int = 1000000
    batch_size: int = 256

    # Training
    learning_starts: int = 10000
    train_frequency: int = 1

    # Twin Q-networks
    use_twin_critics: bool = True

    # Gradient clipping
    max_grad_norm: float = 10.0


@dataclass
class PPOConfig:
    """
    Configuration for Proximal Policy Optimization (PPO).

    PPO is an on-policy algorithm that:
    - Uses clipped surrogate objective (stable updates)
    - Natural for safe battery control
    - Does not require replay buffer
    """

    # Network architecture
    actor_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    critic_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    activation: str = 'relu'

    # Learning parameters
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95  # GAE (Generalized Advantage Estimation) parameter

    # PPO-specific parameters
    clip_epsilon: float = 0.2  # Clipping parameter
    value_loss_coef: float = 0.5  # Value function loss coefficient
    entropy_coef: float = 0.01  # Entropy bonus coefficient
    max_grad_norm: float = 0.5  # Gradient clipping

    # Training
    n_steps: int = 2048  # Steps per rollout
    batch_size: int = 64  # Minibatch size
    n_epochs: int = 10  # Epochs per update
    minibatch_size: int = 64  # Size of minibatches for updates

    # Normalization
    normalize_advantage: bool = True
    normalize_value: bool = True

    # Action distribution
    action_std_init: float = 0.6  # Initial standard deviation for continuous actions
    action_std_decay: float = 0.05  # Decay rate for action std
    action_std_min: float = 0.1  # Minimum action std


@dataclass
class BaseRLConfig:
    """
    Base configuration shared across all RL algorithms.
    """

    # Algorithm selection
    algorithm: str = 'SAC'  # Options: 'DQN', 'DDPG', 'TD3', 'SAC', 'PPO'

    # Environment
    action_type: str = 'continuous'  # 'discrete' or 'continuous'
    state_dim: int = 7  # Dimension of state space
    action_dim: int = 1  # Dimension of action space (discrete: num actions, continuous: dim)

    # Device
    device: str = 'cuda'  # 'cuda' or 'cpu'

    # Random seed
    seed: Optional[int] = 42

    # Logging
    log_interval: int = 1000  # Log every N steps
    eval_interval: int = 10000  # Evaluate every N steps
    save_interval: int = 50000  # Save model every N steps

    # Checkpointing
    checkpoint_dir: str = './checkpoints'
    load_checkpoint: Optional[str] = None

    def get_algorithm_config(self):
        """Get algorithm-specific configuration."""
        config_map = {
            'DQN': DQNConfig(),
            'DDPG': DDPGConfig(),
            'TD3': TD3Config(),
            'SAC': SACConfig(),
            'PPO': PPOConfig(),
        }

        if self.algorithm not in config_map:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")

        return config_map[self.algorithm]
