"""
Proximal Policy Optimization (PPO).

PPO is an on-policy algorithm with clipped surrogate objective.
- Stable policy updates
- Good sample efficiency
- Natural for safe battery control

Reference:
Schulman et al. (2017). "Proximal Policy Optimization Algorithms"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from typing import Dict, Optional, Tuple
from pathlib import Path

from ..config.rl_config import PPOConfig
from ..utils.replay_buffer import RolloutBuffer


class ActorCritic(nn.Module):
    """Combined actor-critic network for PPO."""

    def __init__(self, state_dim: int, action_dim: int, max_action: float, actor_hidden: list, critic_hidden: list):
        super().__init__()
        self.max_action = max_action

        # Actor
        actor_layers = []
        input_dim = state_dim
        for hidden_dim in actor_hidden:
            actor_layers.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU()])
            input_dim = hidden_dim
        self.actor_features = nn.Sequential(*actor_layers)
        self.actor_mean = nn.Linear(actor_hidden[-1], action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic
        critic_layers = []
        input_dim = state_dim
        for hidden_dim in critic_hidden:
            critic_layers.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU()])
            input_dim = hidden_dim
        critic_layers.append(nn.Linear(critic_hidden[-1], 1))
        self.critic = nn.Sequential(*critic_layers)

    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        return self.critic(state)

    def get_action_and_value(self, state: torch.Tensor, action: Optional[torch.Tensor] = None):
        features = self.actor_features(state)
        mean = torch.tanh(self.actor_mean(features)) * self.max_action
        std = self.actor_log_std.exp()

        dist = Normal(mean, std)

        if action is None:
            action = dist.sample()
        else:
            action = action.clamp(-self.max_action, self.max_action)

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(state)

        return action, log_prob, entropy, value


class PPO:
    """Proximal Policy Optimization agent."""

    def __init__(self, state_dim: int, action_dim: int, max_action: float, config: PPOConfig, device: str = 'cpu'):
        self.device = torch.device(device)
        self.config = config
        self.action_dim = action_dim
        self.max_action = max_action

        self.policy = ActorCritic(
            state_dim, action_dim, max_action,
            config.actor_hidden_dims, config.critic_hidden_dims
        ).to(self.device)

        self.optimizer = optim.Adam(self.policy.parameters(), lr=config.learning_rate)

        self.rollout_buffer = RolloutBuffer(
            capacity=config.n_steps,
            state_dim=state_dim,
            action_dim=action_dim,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda
        )

        self.steps = 0
        self.episodes = 0

    def select_action(self, state: np.ndarray, training: bool = True) -> Tuple[np.ndarray, float, float]:
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action, log_prob, _, value = self.policy.get_action_and_value(state_tensor)
            return action.cpu().numpy().squeeze(), log_prob.cpu().item(), value.cpu().item()

    def store_transition(self, state, action, reward, value, log_prob, done):
        self.rollout_buffer.add(state, action, reward, value, log_prob, done)

    def train_step(self) -> Optional[Dict[str, float]]:
        if len(self.rollout_buffer) < self.config.n_steps:
            return None

        # Get last value for GAE
        with torch.no_grad():
            last_state = torch.FloatTensor(self.rollout_buffer.states[self.rollout_buffer.position - 1]).unsqueeze(0).to(self.device)
            last_value = self.policy.get_value(last_state).cpu().item()

        # Compute returns and advantages
        self.rollout_buffer.compute_returns_and_advantages(last_value)

        # Get rollout data
        rollout = self.rollout_buffer.get()

        states = torch.FloatTensor(rollout['states']).to(self.device)
        actions = torch.FloatTensor(rollout['actions']).to(self.device)
        old_log_probs = torch.FloatTensor(rollout['log_probs']).to(self.device)
        returns = torch.FloatTensor(rollout['returns']).to(self.device)
        advantages = torch.FloatTensor(rollout['advantages']).to(self.device)

        # Normalize advantages
        if self.config.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO update
        policy_losses = []
        value_losses = []
        entropies = []

        for _ in range(self.config.n_epochs):
            # Get current policy evaluation
            _, log_probs, entropy, values = self.policy.get_action_and_value(states, actions)

            # Policy loss (clipped surrogate objective)
            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.config.clip_epsilon, 1 + self.config.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            value_loss = F.mse_loss(values.squeeze(), returns)

            # Total loss
            loss = (policy_loss +
                   self.config.value_loss_coef * value_loss -
                   self.config.entropy_coef * entropy.mean())

            self.optimizer.zero_grad()
            loss.backward()
            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
            self.optimizer.step()

            policy_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())
            entropies.append(entropy.mean().item())

        # Clear buffer
        self.rollout_buffer.clear()
        self.steps += 1

        return {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropies),
        }

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({'policy': self.policy.state_dict()}, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy'])
