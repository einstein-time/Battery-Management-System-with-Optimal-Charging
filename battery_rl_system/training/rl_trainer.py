"""RL training orchestrator for battery management."""

import numpy as np
from typing import Dict, Optional
import torch
from pathlib import Path

from ..environment.battery_env import BatteryChargingEnv
from ..algorithms.dqn import DQN
from ..algorithms.ddpg import DDPG
from ..algorithms.td3 import TD3
from ..algorithms.sac import SAC
from ..algorithms.ppo import PPO
from ..utils.logger import Logger
from ..config.training_config import TrainingConfig
from ..config.rl_config import BaseRLConfig


class RLTrainer:
    """Trainer for RL agents on battery environment."""

    def __init__(self, env: BatteryChargingEnv, agent, config: TrainingConfig, logger: Optional[Logger] = None):
        """
        Initialize trainer.

        Args:
            env: Battery environment
            agent: RL agent (DQN, DDPG, TD3, SAC, or PPO)
            config: Training configuration
            logger: Logger for metrics
        """
        self.env = env
        self.agent = agent
        self.config = config
        self.logger = logger if logger else Logger()

        self.total_steps = 0
        self.episode = 0

    def train(self) -> Dict:
        """
        Train the agent.

        Returns:
            Training statistics
        """
        best_reward = -float('inf')

        while self.total_steps < self.config.total_timesteps:
            episode_reward, episode_steps = self._train_episode()

            self.episode += 1
            self.total_steps += episode_steps

            # Log metrics
            self.logger.log('episode_reward', episode_reward, self.total_steps)
            self.logger.log('episode_length', episode_steps, self.total_steps)

            # Save best model
            if episode_reward > best_reward:
                best_reward = episode_reward
                if self.config.save_best_only:
                    save_path = Path(self.config.checkpoint_dir) / 'best_model.pt'
                    self.agent.save(str(save_path))

            # Periodic saving
            if self.total_steps % self.config.save_freq == 0:
                save_path = Path(self.config.checkpoint_dir) / f'model_step_{self.total_steps}.pt'
                self.agent.save(str(save_path))

            # Logging
            if self.episode % self.config.log_interval == 0:
                self.logger.print(f"Episode {self.episode} | Steps: {self.total_steps} | Reward: {episode_reward:.2f}")

        return {'total_episodes': self.episode, 'total_steps': self.total_steps, 'best_reward': best_reward}

    def _train_episode(self) -> tuple:
        """Train for one episode."""
        state = self.env.reset()
        episode_reward = 0
        steps = 0

        done = False

        while not done:
            # Select action
            if isinstance(self.agent, (DQN,)):
                action = self.agent.select_action(state, training=True)
            elif isinstance(self.agent, (DDPG, TD3, SAC)):
                action = self.agent.select_action(state, training=True)
            elif isinstance(self.agent, PPO):
                action, log_prob, value = self.agent.select_action(state, training=True)
            else:
                raise ValueError(f"Unknown agent type: {type(self.agent)}")

            # Execute action
            next_state, reward, done, info = self.env.step(action)

            # Store transition
            if isinstance(self.agent, PPO):
                self.agent.store_transition(state, action, reward, value, log_prob, done)
            else:
                self.agent.store_transition(state, action, reward, next_state, done)

            # Train agent
            if self.total_steps >= self.config.learning_starts if hasattr(self.config, 'learning_starts') else 0:
                train_metrics = self.agent.train_step()
                if train_metrics:
                    for key, value in train_metrics.items():
                        self.logger.log(f'train/{key}', value, self.total_steps)

            state = next_state
            episode_reward += reward
            steps += 1
            self.total_steps += 1

            if steps >= self.config.max_episode_steps:
                break

        return episode_reward, steps

    def evaluate(self, num_episodes: int = 10) -> Dict:
        """
        Evaluate agent.

        Args:
            num_episodes: Number of episodes to evaluate

        Returns:
            Evaluation metrics
        """
        rewards = []
        successes = []

        for _ in range(num_episodes):
            state = self.env.reset()
            episode_reward = 0
            done = False

            while not done:
                if isinstance(self.agent, (DQN,)):
                    action = self.agent.select_action(state, training=False)
                elif isinstance(self.agent, (DDPG, TD3, SAC)):
                    action = self.agent.select_action(state, training=False)
                elif isinstance(self.agent, PPO):
                    action, _, _ = self.agent.select_action(state, training=False)

                state, reward, done, info = self.env.step(action)
                episode_reward += reward

            rewards.append(episode_reward)
            successes.append(1 if info.get('termination_reason') == 'success' else 0)

        return {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'success_rate': np.mean(successes),
        }
