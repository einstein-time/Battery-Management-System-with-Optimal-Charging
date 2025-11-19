"""
Twin Delayed Deep Deterministic Policy Gradient (TD3).

Improvements over DDPG:
1. Twin Q-networks (clipped double Q-learning)
2. Delayed policy updates
3. Target policy smoothing

Reference:
Fujimoto et al. (2018). "Addressing Function Approximation Error in Actor-Critic Methods"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, Optional
from pathlib import Path

from ..config.rl_config import TD3Config
from ..utils.replay_buffer import ReplayBuffer
from .ddpg import Actor, Critic


class TD3:
    """
    TD3 agent with twin critics and delayed policy updates.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float,
        config: TD3Config,
        device: str = 'cpu'
    ):
        """Initialize TD3 agent."""
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = max_action
        self.config = config
        self.device = torch.device(device)

        # Actor
        self.actor = Actor(state_dim, action_dim, max_action, config.actor_hidden_dims).to(self.device)
        self.actor_target = Actor(state_dim, action_dim, max_action, config.actor_hidden_dims).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config.actor_learning_rate)

        # Twin critics
        self.critic1 = Critic(state_dim, action_dim, config.critic_hidden_dims).to(self.device)
        self.critic1_target = Critic(state_dim, action_dim, config.critic_hidden_dims).to(self.device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())

        self.critic2 = Critic(state_dim, action_dim, config.critic_hidden_dims).to(self.device)
        self.critic2_target = Critic(state_dim, action_dim, config.critic_hidden_dims).to(self.device)
        self.critic2_target.load_state_dict(self.critic2.state_dict())

        self.critic_optimizer = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=config.critic_learning_rate
        )

        # Replay buffer
        self.replay_buffer = ReplayBuffer(config.buffer_size, state_dim, action_dim)

        self.steps = 0
        self.episodes = 0

    def select_action(self, state: np.ndarray, training: bool = True, noise_scale: float = 1.0) -> np.ndarray:
        """Select action with optional noise."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action = self.actor(state_tensor).cpu().numpy().squeeze()

        if training:
            noise = np.random.normal(0, self.config.exploration_noise * noise_scale, size=self.action_dim)
            action = np.clip(action + noise, -self.max_action, self.max_action)

        return action

    def store_transition(self, state, action, reward, next_state, done):
        """Store transition."""
        self.replay_buffer.add(state, action, reward, next_state, done)

    def train_step(self) -> Optional[Dict[str, float]]:
        """Training step."""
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
            # Target policy smoothing
            noise = (torch.randn_like(actions) * self.config.target_policy_noise).clamp(
                -self.config.target_noise_clip, self.config.target_noise_clip
            )
            next_actions = (self.actor_target(next_states) + noise).clamp(-self.max_action, self.max_action)

            # Clipped double Q-learning
            target_q1 = self.critic1_target(next_states, next_actions)
            target_q2 = self.critic2_target(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)
            target_q = rewards + self.config.gamma * (1 - dones) * target_q

        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)

        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                list(self.critic1.parameters()) + list(self.critic2.parameters()),
                self.config.max_grad_norm
            )
        self.critic_optimizer.step()

        actor_loss = None

        # Delayed policy update
        if self.steps % self.config.policy_delay == 0:
            actor_actions = self.actor(states)
            actor_loss = -self.critic1(states, actor_actions).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
            self.actor_optimizer.step()

            # Soft update targets
            for target_param, param in zip(self.actor_target.parameters(), self.actor.parameters()):
                target_param.data.copy_(self.config.tau * param.data + (1 - self.config.tau) * target_param.data)

            for target_param, param in zip(self.critic1_target.parameters(), self.critic1.parameters()):
                target_param.data.copy_(self.config.tau * param.data + (1 - self.config.tau) * target_param.data)

            for target_param, param in zip(self.critic2_target.parameters(), self.critic2.parameters()):
                target_param.data.copy_(self.config.tau * param.data + (1 - self.config.tau) * target_param.data)

        self.steps += 1

        metrics = {
            'critic_loss': critic_loss.item(),
            'q_value': current_q1.mean().item(),
        }
        if actor_loss is not None:
            metrics['actor_loss'] = actor_loss.item()

        return metrics

    def save(self, path: str):
        """Save agent."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            'actor': self.actor.state_dict(),
            'critic1': self.critic1.state_dict(),
            'critic2': self.critic2.state_dict(),
            'steps': self.steps,
        }
        torch.save(checkpoint, path)

    def load(self, path: str):
        """Load agent."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic1.load_state_dict(checkpoint['critic1'])
        self.critic2.load_state_dict(checkpoint['critic2'])
        self.steps = checkpoint['steps']
