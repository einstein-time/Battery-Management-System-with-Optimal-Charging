"""
Deep Q-Network (DQN) implementation for discrete action spaces.

Enhancements:
- Double DQN (reduces overestimation bias)
- Dueling architecture (separates value and advantage)
- Prioritized experience replay
- Target network with soft updates

Reference:
- Mnih et al. (2015). "Human-level control through deep reinforcement learning"
- Van Hasselt et al. (2016). "Deep Reinforcement Learning with Double Q-learning"
- Wang et al. (2016). "Dueling Network Architectures for Deep Reinforcement Learning"
- Schaul et al. (2016). "Prioritized Experience Replay"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, Optional, Tuple
from pathlib import Path

from ..config.rl_config import DQNConfig
from ..utils.replay_buffer import PrioritizedReplayBuffer, ReplayBuffer


class DuelingQNetwork(nn.Module):
    """
    Dueling network architecture for Q-learning.

    Separates state value V(s) and advantage A(s,a):
    Q(s,a) = V(s) + (A(s,a) - mean(A(s,:)))

    This decomposition helps learning in states where actions
    don't significantly affect returns.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: list = [256, 256],
        activation: str = 'relu'
    ):
        """
        Initialize dueling Q-network.

        Args:
            state_dim: State space dimension
            action_dim: Action space dimension
            hidden_dims: Hidden layer dimensions
            activation: Activation function
        """
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim

        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'elu':
            self.activation = nn.ELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Shared feature extractor
        layers = []
        input_dim = state_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(self.activation)
            input_dim = hidden_dim

        self.feature_extractor = nn.Sequential(*layers)

        # Value stream (V(s))
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dims[-1], 128),
            self.activation,
            nn.Linear(128, 1)
        )

        # Advantage stream (A(s,a))
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dims[-1], 128),
            self.activation,
            nn.Linear(128, action_dim)
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            state: State tensor [batch_size, state_dim]

        Returns:
            Q-values [batch_size, action_dim]
        """
        # Extract features
        features = self.feature_extractor(state)

        # Compute value and advantage
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Combine using dueling formula
        # Q(s,a) = V(s) + (A(s,a) - mean_a(A(s,a)))
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

        return q_values


class DQN:
    """
    Deep Q-Network agent for discrete action spaces.

    Features:
    - Double DQN for reduced overestimation
    - Dueling architecture
    - Prioritized experience replay
    - Epsilon-greedy exploration
    - Target network with soft/hard updates
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: DQNConfig,
        device: str = 'cpu'
    ):
        """
        Initialize DQN agent.

        Args:
            state_dim: State space dimension
            action_dim: Action space dimension (number of discrete actions)
            config: DQN configuration
            device: Device to run on ('cpu' or 'cuda')
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        self.device = torch.device(device)

        # Q-networks
        self.q_network = DuelingQNetwork(
            state_dim,
            action_dim,
            config.hidden_dims,
            config.activation
        ).to(self.device)

        self.target_network = DuelingQNetwork(
            state_dim,
            action_dim,
            config.hidden_dims,
            config.activation
        ).to(self.device)

        # Initialize target network with same weights
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        # Optimizer
        self.optimizer = optim.Adam(
            self.q_network.parameters(),
            lr=config.learning_rate
        )

        # Replay buffer
        if config.priority_alpha > 0:
            self.replay_buffer = PrioritizedReplayBuffer(
                capacity=config.buffer_size,
                state_dim=state_dim,
                action_dim=1,  # DQN uses scalar actions
                alpha=config.priority_alpha,
                beta_start=config.priority_beta_start,
                beta_end=config.priority_beta_end
            )
            self.use_prioritized_replay = True
        else:
            self.replay_buffer = ReplayBuffer(
                capacity=config.buffer_size,
                state_dim=state_dim,
                action_dim=1
            )
            self.use_prioritized_replay = False

        # Exploration
        self.epsilon = config.epsilon_start
        self.epsilon_end = config.epsilon_end
        self.epsilon_decay = config.epsilon_decay

        # Training state
        self.steps = 0
        self.episodes = 0
        self.update_counter = 0

    def select_action(
        self,
        state: np.ndarray,
        training: bool = True
    ) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Current state
            training: If True, use exploration; else greedy

        Returns:
            Selected action (integer)
        """
        # Epsilon-greedy exploration
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)

        # Greedy action
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            action = q_values.argmax(dim=1).item()

        return action

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Store transition in replay buffer."""
        self.replay_buffer.add(
            state,
            np.array([action]),
            reward,
            next_state,
            done
        )

    def train_step(self) -> Optional[Dict[str, float]]:
        """
        Perform one training step.

        Returns:
            Dictionary of training metrics or None if buffer too small
        """
        # Check if enough samples
        if len(self.replay_buffer) < self.config.batch_size:
            return None

        # Sample batch
        if self.use_prioritized_replay:
            batch, indices, weights = self.replay_buffer.sample(self.config.batch_size)
            weights = torch.FloatTensor(weights).to(self.device)
        else:
            batch = self.replay_buffer.sample(self.config.batch_size)
            indices = None
            weights = torch.ones(self.config.batch_size).to(self.device)

        # Convert to tensors
        states = torch.FloatTensor(batch['states']).to(self.device)
        actions = torch.LongTensor(batch['actions']).squeeze(1).to(self.device)
        rewards = torch.FloatTensor(batch['rewards']).to(self.device)
        next_states = torch.FloatTensor(batch['next_states']).to(self.device)
        dones = torch.FloatTensor(batch['dones']).to(self.device)

        # Current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))

        # Compute target Q-values
        with torch.no_grad():
            if self.config.use_double_dqn:
                # Double DQN: use online network to select action
                next_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
                # Use target network to evaluate
                next_q_values = self.target_network(next_states).gather(1, next_actions)
            else:
                # Standard DQN
                next_q_values = self.target_network(next_states).max(dim=1, keepdim=True)[0]

            # TD target
            target_q_values = rewards + self.config.gamma * next_q_values * (1 - dones)

        # Compute TD errors for prioritization
        td_errors = torch.abs(current_q_values - target_q_values).detach().cpu().numpy()

        # Compute loss (weighted by importance sampling)
        elementwise_loss = F.mse_loss(current_q_values, target_q_values, reduction='none')
        loss = (weights.unsqueeze(1) * elementwise_loss).mean()

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.q_network.parameters(),
                self.config.max_grad_norm
            )

        self.optimizer.step()

        # Update priorities in replay buffer
        if self.use_prioritized_replay and indices is not None:
            self.replay_buffer.update_priorities(indices, td_errors.squeeze())

        # Update target network
        self.update_counter += 1

        if self.update_counter % self.config.target_update_frequency == 0:
            self._update_target_network()

        # Decay epsilon
        self.epsilon = max(
            self.epsilon_end,
            self.epsilon * self.epsilon_decay
        )

        self.steps += 1

        # Return metrics
        return {
            'loss': loss.item(),
            'q_value': current_q_values.mean().item(),
            'epsilon': self.epsilon,
            'td_error': np.mean(td_errors),
        }

    def _update_target_network(self):
        """Update target network (soft or hard update)."""
        if self.config.tau < 1.0:
            # Soft update: θ_target = τ*θ + (1-τ)*θ_target
            for target_param, param in zip(
                self.target_network.parameters(),
                self.q_network.parameters()
            ):
                target_param.data.copy_(
                    self.config.tau * param.data +
                    (1 - self.config.tau) * target_param.data
                )
        else:
            # Hard update
            self.target_network.load_state_dict(self.q_network.state_dict())

    def save(self, path: str):
        """
        Save agent to file.

        Args:
            path: Path to save checkpoint
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps,
            'episodes': self.episodes,
        }

        torch.save(checkpoint, path)

    def load(self, path: str):
        """
        Load agent from file.

        Args:
            path: Path to checkpoint
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.steps = checkpoint['steps']
        self.episodes = checkpoint['episodes']
