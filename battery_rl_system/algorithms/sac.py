"""
Soft Actor-Critic (SAC) - Maximum Entropy RL.

SAC maximizes both expected return and entropy, leading to:
- Better exploration
- More robust policies
- Automatic temperature tuning

Reference:
Haarnoja et al. (2018). "Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from typing import Dict, Optional, Tuple
from pathlib import Path

from ..config.rl_config import SACConfig
from ..utils.replay_buffer import ReplayBuffer


LOG_STD_MIN = -20
LOG_STD_MAX = 2


class GaussianActor(nn.Module):
    """Stochastic actor for SAC (Gaussian policy)."""

    def __init__(self, state_dim: int, action_dim: int, max_action: float, hidden_dims: list = [256, 256]):
        super().__init__()
        self.max_action = max_action

        layers = []
        input_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU()])
            input_dim = hidden_dim

        self.feature_layers = nn.Sequential(*layers)
        self.mean_layer = nn.Linear(hidden_dims[-1], action_dim)
        self.log_std_layer = nn.Linear(hidden_dims[-1], action_dim)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returns mean and log_std."""
        features = self.feature_layers(state)
        mean = self.mean_layer(features)
        log_std = self.log_std_layer(features)
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample action using reparameterization trick."""
        mean, log_std = self.forward(state)
        std = log_std.exp()

        normal = Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.max_action

        # Compute log probability
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(self.max_action * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)

        return action, log_prob


class SAC:
    """Soft Actor-Critic agent."""

    def __init__(self, state_dim: int, action_dim: int, max_action: float, config: SACConfig, device: str = 'cpu'):
        self.device = torch.device(device)
        self.config = config

        # Actor
        self.actor = GaussianActor(state_dim, action_dim, max_action, config.actor_hidden_dims).to(self.device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config.actor_learning_rate)

        # Twin critics (from ddpg module)
        from .ddpg import Critic
        self.critic1 = Critic(state_dim, action_dim, config.critic_hidden_dims).to(self.device)
        self.critic2 = Critic(state_dim, action_dim, config.critic_hidden_dims).to(self.device)
        self.critic1_target = Critic(state_dim, action_dim, config.critic_hidden_dims).to(self.device)
        self.critic2_target = Critic(state_dim, action_dim, config.critic_hidden_dims).to(self.device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())

        self.critic_optimizer = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=config.critic_learning_rate
        )

        # Automatic temperature tuning
        if config.alpha is None:
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=config.alpha_learning_rate)
            self.target_entropy = config.target_entropy if config.target_entropy else -action_dim
        else:
            self.log_alpha = torch.log(torch.tensor(config.alpha, device=self.device))
            self.alpha_optimizer = None

        self.replay_buffer = ReplayBuffer(config.buffer_size, state_dim, action_dim)
        self.steps = 0

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def select_action(self, state: np.ndarray, training: bool = True) -> np.ndarray:
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            if training:
                action, _ = self.actor.sample(state_tensor)
            else:
                mean, _ = self.actor.forward(state_tensor)
                action = torch.tanh(mean) * self.actor.max_action
            return action.cpu().numpy().squeeze()

    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.add(state, action, reward, next_state, done)

    def train_step(self) -> Optional[Dict[str, float]]:
        if len(self.replay_buffer) < self.config.batch_size:
            return None

        batch = self.replay_buffer.sample(self.config.batch_size)
        states = torch.FloatTensor(batch['states']).to(self.device)
        actions = torch.FloatTensor(batch['actions']).to(self.device)
        rewards = torch.FloatTensor(batch['rewards']).to(self.device)
        next_states = torch.FloatTensor(batch['next_states']).to(self.device)
        dones = torch.FloatTensor(batch['dones']).to(self.device)

        # Update critics
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.sample(next_states)
            target_q1 = self.critic1_target(next_states, next_actions)
            target_q2 = self.critic2_target(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs
            target_q = rewards + self.config.gamma * (1 - dones) * target_q

        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Update actor
        new_actions, log_probs = self.actor.sample(states)
        q1 = self.critic1(states, new_actions)
        q2 = self.critic2(states, new_actions)
        actor_loss = (self.alpha * log_probs - torch.min(q1, q2)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Update temperature
        alpha_loss = None
        if self.alpha_optimizer:
            alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

        # Update targets
        for target_param, param in zip(self.critic1_target.parameters(), self.critic1.parameters()):
            target_param.data.copy_(self.config.tau * param.data + (1 - self.config.tau) * target_param.data)
        for target_param, param in zip(self.critic2_target.parameters(), self.critic2.parameters()):
            target_param.data.copy_(self.config.tau * param.data + (1 - self.config.tau) * target_param.data)

        self.steps += 1

        metrics = {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item(),
            'alpha': self.alpha.item(),
            'q_value': current_q1.mean().item(),
        }
        if alpha_loss:
            metrics['alpha_loss'] = alpha_loss.item()

        return metrics

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({'actor': self.actor.state_dict(), 'critic1': self.critic1.state_dict(),
                    'critic2': self.critic2.state_dict(), 'log_alpha': self.log_alpha}, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic1.load_state_dict(checkpoint['critic1'])
        self.critic2.load_state_dict(checkpoint['critic2'])
        self.log_alpha = checkpoint['log_alpha']
