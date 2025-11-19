"""
Deep Deterministic Policy Gradient (DDPG) implementation.

DDPG is an actor-critic algorithm for continuous control.
Uses deterministic policy and off-policy learning.

Reference:
Lillicrap et al. (2016). "Continuous control with deep reinforcement learning"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, Optional, Tuple
from pathlib import Path

from ..config.rl_config import DDPGConfig
from ..utils.replay_buffer import ReplayBuffer


class Actor(nn.Module):
    """
    Actor network for DDPG.

    Maps states to deterministic actions.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float,
        hidden_dims: list = [256, 256]
    ):
        """
        Initialize actor network.

        Args:
            state_dim: State dimension
            action_dim: Action dimension
            max_action: Maximum action value
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()

        self.max_action = max_action

        # Build network
        layers = []
        input_dim = state_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        self.feature_layers = nn.Sequential(*layers)
        self.output_layer = nn.Linear(hidden_dims[-1], action_dim)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            state: State tensor

        Returns:
            Action tensor (scaled by max_action)
        """
        features = self.feature_layers(state)
        action = torch.tanh(self.output_layer(features))
        return action * self.max_action


class Critic(nn.Module):
    """
    Critic network for DDPG.

    Estimates Q-value Q(s,a).
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: list = [256, 256]
    ):
        """
        Initialize critic network.

        Args:
            state_dim: State dimension
            action_dim: Action dimension
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()

        # Build network
        # Concatenate state and action
        layers = []
        input_dim = state_dim + action_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        layers.append(nn.Linear(hidden_dims[-1], 1))

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            state: State tensor
            action: Action tensor

        Returns:
            Q-value
        """
        x = torch.cat([state, action], dim=1)
        return self.network(x)


class OrnsteinUhlenbeckNoise:
    """
    Ornstein-Uhlenbeck process for exploration noise.

    Generates temporally correlated noise.
    """

    def __init__(
        self,
        size: int,
        mu: float = 0.0,
        theta: float = 0.15,
        sigma: float = 0.2
    ):
        """
        Initialize OU noise process.

        Args:
            size: Dimension of noise
            mu: Mean reversion level
            theta: Mean reversion rate
            sigma: Volatility
        """
        self.size = size
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(self.size) * self.mu

    def sample(self) -> np.ndarray:
        """Sample noise."""
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.size)
        self.state += dx
        return self.state

    def reset(self):
        """Reset noise state."""
        self.state = np.ones(self.size) * self.mu


class DDPG:
    """
    Deep Deterministic Policy Gradient agent.

    Features:
    - Deterministic policy
    - Off-policy learning
    - Experience replay
    - Target networks
    - OU noise for exploration
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float,
        config: DDPGConfig,
        device: str = 'cpu'
    ):
        """
        Initialize DDPG agent.

        Args:
            state_dim: State space dimension
            action_dim: Action space dimension
            max_action: Maximum action value
            config: DDPG configuration
            device: Device to run on
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.config = config
        self.device = torch.device(device)

        # Actor networks
        self.actor = Actor(
            state_dim,
            action_dim,
            max_action,
            config.actor_hidden_dims
        ).to(self.device)

        self.actor_target = Actor(
            state_dim,
            action_dim,
            max_action,
            config.actor_hidden_dims
        ).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        # Critic networks
        self.critic = Critic(
            state_dim,
            action_dim,
            config.critic_hidden_dims
        ).to(self.device)

        self.critic_target = Critic(
            state_dim,
            action_dim,
            config.critic_hidden_dims
        ).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=config.actor_learning_rate
        )

        self.critic_optimizer = optim.Adam(
            self.critic.parameters(),
            lr=config.critic_learning_rate
        )

        # Replay buffer
        self.replay_buffer = ReplayBuffer(
            capacity=config.buffer_size,
            state_dim=state_dim,
            action_dim=action_dim
        )

        # Exploration noise
        self.exploration_noise = OrnsteinUhlenbeckNoise(
            size=action_dim,
            theta=config.noise_theta,
            sigma=config.noise_sigma
        )

        # Training state
        self.steps = 0
        self.episodes = 0

    def select_action(
        self,
        state: np.ndarray,
        training: bool = True,
        noise_scale: float = 1.0
    ) -> np.ndarray:
        """
        Select action using actor network with optional noise.

        Args:
            state: Current state
            training: If True, add exploration noise
            noise_scale: Scale factor for noise

        Returns:
            Selected action
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action = self.actor(state_tensor).cpu().numpy().squeeze()

        # Add exploration noise during training
        if training:
            noise = self.exploration_noise.sample() * noise_scale * self.config.exploration_noise
            action = action + noise
            action = np.clip(action, -self.max_action, self.max_action)

        return action

    def store_transition(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Store transition in replay buffer."""
        self.replay_buffer.add(state, action, reward, next_state, done)

    def train_step(self) -> Optional[Dict[str, float]]:
        """
        Perform one training step.

        Returns:
            Dictionary of training metrics
        """
        if len(self.replay_buffer) < self.config.batch_size:
            return None

        # Sample batch
        batch = self.replay_buffer.sample(self.config.batch_size)

        states = torch.FloatTensor(batch['states']).to(self.device)
        actions = torch.FloatTensor(batch['actions']).to(self.device)
        rewards = torch.FloatTensor(batch['rewards']).to(self.device)
        next_states = torch.FloatTensor(batch['next_states']).to(self.device)
        dones = torch.FloatTensor(batch['dones']).to(self.device)

        # -------- Update Critic --------
        with torch.no_grad():
            # Target actions
            next_actions = self.actor_target(next_states)

            # Target Q-values
            target_q = self.critic_target(next_states, next_actions)

            # TD target
            target_q = rewards + self.config.gamma * (1 - dones) * target_q

        # Current Q-values
        current_q = self.critic(states, actions)

        # Critic loss
        critic_loss = F.mse_loss(current_q, target_q)

        # Optimize critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()

        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(),
                self.config.max_grad_norm
            )

        self.critic_optimizer.step()

        # -------- Update Actor --------
        # Actor loss: -Q(s, π(s))
        actor_actions = self.actor(states)
        actor_loss = -self.critic(states, actor_actions).mean()

        # Optimize actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()

        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(),
                self.config.max_grad_norm
            )

        self.actor_optimizer.step()

        # -------- Update Target Networks --------
        self._soft_update_target()

        self.steps += 1

        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item(),
            'q_value': current_q.mean().item(),
        }

    def _soft_update_target(self):
        """Soft update target networks."""
        for target_param, param in zip(self.actor_target.parameters(), self.actor.parameters()):
            target_param.data.copy_(
                self.config.tau * param.data + (1 - self.config.tau) * target_param.data
            )

        for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(
                self.config.tau * param.data + (1 - self.config.tau) * target_param.data
            )

    def save(self, path: str):
        """Save agent."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'actor': self.actor.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'steps': self.steps,
            'episodes': self.episodes,
        }

        torch.save(checkpoint, path)

    def load(self, path: str):
        """Load agent."""
        checkpoint = torch.load(path, map_location=self.device)

        self.actor.load_state_dict(checkpoint['actor'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.steps = checkpoint['steps']
        self.episodes = checkpoint['episodes']
