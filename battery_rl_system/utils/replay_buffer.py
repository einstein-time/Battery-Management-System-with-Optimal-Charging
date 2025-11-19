"""
Replay buffers for off-policy RL algorithms.

This module implements:
- Standard replay buffer (uniform sampling)
- Prioritized experience replay (PER)
- Rollout buffer (for on-policy algorithms like PPO)
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
import random
from collections import deque


class ReplayBuffer:
    """
    Standard replay buffer with uniform sampling.

    Used by: DQN, DDPG, TD3, SAC

    Stores transitions (s, a, r, s', done) and samples uniformly.
    """

    def __init__(self, capacity: int, state_dim: int, action_dim: int):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of transitions to store
            state_dim: Dimension of state space
            action_dim: Dimension of action space
        """
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Pre-allocate memory for efficiency
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

        self.position = 0
        self.size = 0

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """
        Add a transition to the buffer.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
        """
        # Ensure correct shapes
        if action.ndim == 0:
            action = np.array([action])

        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.dones[self.position] = done

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        """
        Sample a batch of transitions uniformly.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Dictionary with keys: states, actions, rewards, next_states, dones
        """
        indices = np.random.randint(0, self.size, size=batch_size)

        return {
            'states': self.states[indices],
            'actions': self.actions[indices],
            'rewards': self.rewards[indices],
            'next_states': self.next_states[indices],
            'dones': self.dones[indices],
        }

    def __len__(self) -> int:
        """Return current buffer size."""
        return self.size

    def clear(self):
        """Clear the buffer."""
        self.position = 0
        self.size = 0


class PrioritizedReplayBuffer:
    """
    Prioritized experience replay buffer.

    Samples transitions with probability proportional to their TD error.
    Transitions with higher error are sampled more frequently.

    Uses sum tree data structure for efficient sampling.

    Reference:
    Schaul et al. (2016). "Prioritized Experience Replay"
    """

    def __init__(
        self,
        capacity: int,
        state_dim: int,
        action_dim: int,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_end: float = 1.0,
        beta_steps: int = 100000
    ):
        """
        Initialize prioritized replay buffer.

        Args:
            capacity: Maximum buffer size
            state_dim: State dimension
            action_dim: Action dimension
            alpha: Prioritization exponent (0=uniform, 1=full prioritization)
            beta_start: Initial importance sampling correction
            beta_end: Final importance sampling correction
            beta_steps: Steps to anneal beta from start to end
        """
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_steps = beta_steps

        # Data storage
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

        # Priority storage (sum tree)
        tree_capacity = 2 * (2 ** int(np.ceil(np.log2(capacity)))) - 1
        self.tree = np.zeros(tree_capacity)
        self.max_priority = 1.0

        self.position = 0
        self.size = 0
        self.step_count = 0

    def _tree_index(self, data_index: int) -> int:
        """Convert data index to tree index."""
        return data_index + len(self.tree) // 2

    def _update_tree(self, tree_index: int, priority: float):
        """Update priority in sum tree."""
        change = priority - self.tree[tree_index]
        self.tree[tree_index] = priority

        # Propagate change up the tree
        while tree_index > 0:
            tree_index = (tree_index - 1) // 2
            self.tree[tree_index] += change

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Add transition with maximum priority."""
        if action.ndim == 0:
            action = np.array([action])

        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.dones[self.position] = done

        # Set maximum priority for new transition
        tree_idx = self._tree_index(self.position)
        self._update_tree(tree_idx, self.max_priority ** self.alpha)

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _sample_index(self, value: float) -> int:
        """Sample index based on cumulative priority."""
        parent = 0

        while True:
            left = 2 * parent + 1
            right = left + 1

            if left >= len(self.tree):
                # Leaf node
                return parent - len(self.tree) // 2

            if value <= self.tree[left]:
                parent = left
            else:
                value -= self.tree[left]
                parent = right

    def sample(self, batch_size: int) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """
        Sample batch with prioritized sampling.

        Args:
            batch_size: Number of samples

        Returns:
            batch: Dictionary of transitions
            indices: Indices of sampled transitions
            weights: Importance sampling weights
        """
        indices = []
        priorities = []

        # Divide priority range into segments
        segment_size = self.tree[0] / batch_size

        # Update beta (annealing)
        self.step_count += 1
        progress = min(1.0, self.step_count / self.beta_steps)
        beta = self.beta_start + progress * (self.beta_end - self.beta_start)

        for i in range(batch_size):
            # Sample from each segment
            lower = segment_size * i
            upper = segment_size * (i + 1)
            value = np.random.uniform(lower, upper)

            # Find corresponding index
            idx = self._sample_index(value)
            indices.append(idx)

            # Get priority
            tree_idx = self._tree_index(idx)
            priorities.append(self.tree[tree_idx])

        indices = np.array(indices)
        priorities = np.array(priorities)

        # Compute importance sampling weights
        # w_i = (N * P(i))^(-beta) / max_w
        probs = priorities / self.tree[0]
        weights = (self.size * probs) ** (-beta)
        weights /= weights.max()  # Normalize

        # Get transitions
        batch = {
            'states': self.states[indices],
            'actions': self.actions[indices],
            'rewards': self.rewards[indices],
            'next_states': self.next_states[indices],
            'dones': self.dones[indices],
        }

        return batch, indices, weights

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        """
        Update priorities for sampled transitions.

        Args:
            indices: Indices of transitions
            priorities: New priorities (typically TD errors)
        """
        for idx, priority in zip(indices, priorities):
            # Clamp priority to avoid zero
            priority = max(priority, 1e-6)

            # Update max priority
            self.max_priority = max(self.max_priority, priority)

            # Update tree
            tree_idx = self._tree_index(idx)
            self._update_tree(tree_idx, priority ** self.alpha)

    def __len__(self) -> int:
        return self.size


class RolloutBuffer:
    """
    Rollout buffer for on-policy algorithms (PPO, A2C).

    Stores complete rollouts and computes advantages using GAE.

    Reference:
    Schulman et al. (2018). "Proximal Policy Optimization Algorithms"
    """

    def __init__(
        self,
        capacity: int,
        state_dim: int,
        action_dim: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95
    ):
        """
        Initialize rollout buffer.

        Args:
            capacity: Maximum rollout size
            state_dim: State dimension
            action_dim: Action dimension
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
        """
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        # Storage
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.values = np.zeros((capacity,), dtype=np.float32)
        self.log_probs = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)

        # Computed during finalization
        self.returns = np.zeros((capacity,), dtype=np.float32)
        self.advantages = np.zeros((capacity,), dtype=np.float32)

        self.position = 0
        self.full = False

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        value: float,
        log_prob: float,
        done: bool
    ):
        """
        Add a transition to the buffer.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            value: Value estimate V(s)
            log_prob: Log probability of action
            done: Whether episode ended
        """
        if action.ndim == 0:
            action = np.array([action])

        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.values[self.position] = value
        self.log_probs[self.position] = log_prob
        self.dones[self.position] = done

        self.position += 1

        if self.position >= self.capacity:
            self.full = True
            self.position = 0

    def compute_returns_and_advantages(self, last_value: float = 0.0):
        """
        Compute returns and advantages using GAE.

        GAE (Generalized Advantage Estimation):
        A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...

        Where δ_t = r_t + γV(s_{t+1}) - V(s_t)

        Args:
            last_value: Value estimate for the last state
        """
        size = self.capacity if self.full else self.position

        # Compute TD residuals
        last_gae = 0
        for t in reversed(range(size)):
            if t == size - 1:
                next_value = last_value
                next_done = 0.0
            else:
                next_value = self.values[t + 1]
                next_done = self.dones[t + 1]

            # TD residual
            delta = self.rewards[t] + self.gamma * next_value * (1 - next_done) - self.values[t]

            # GAE
            self.advantages[t] = last_gae = delta + self.gamma * self.gae_lambda * (1 - next_done) * last_gae

        # Compute returns
        self.returns = self.advantages + self.values[:size]

    def get(self) -> Dict[str, np.ndarray]:
        """
        Get all rollout data.

        Returns:
            Dictionary with all rollout data
        """
        size = self.capacity if self.full else self.position

        return {
            'states': self.states[:size],
            'actions': self.actions[:size],
            'rewards': self.rewards[:size],
            'returns': self.returns[:size],
            'values': self.values[:size],
            'log_probs': self.log_probs[:size],
            'advantages': self.advantages[:size],
            'dones': self.dones[:size],
        }

    def clear(self):
        """Clear the buffer."""
        self.position = 0
        self.full = False

    def __len__(self) -> int:
        return self.capacity if self.full else self.position
