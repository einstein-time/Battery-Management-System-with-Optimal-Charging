"""
Hyperparameter tuning using Optuna.

This module implements automated hyperparameter optimization for RL agents
using Bayesian optimization.
"""

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import numpy as np
from typing import Dict, Optional, Callable
import torch
from pathlib import Path

from ..environment.battery_env import BatteryChargingEnv
from ..algorithms.sac import SAC
from ..algorithms.td3 import TD3
from ..config.rl_config import SACConfig, TD3Config
from ..config.battery_config import BatteryConfig


class HyperparameterTuner:
    """
    Hyperparameter tuner for RL agents using Optuna.

    Optimizes hyperparameters by running multiple trials with different
    configurations and selecting the best performing one.
    """

    def __init__(
        self,
        algorithm: str,
        env_config: BatteryConfig,
        n_trials: int = 100,
        n_eval_episodes: int = 10,
        optimization_metric: str = 'mean_reward',
        study_name: Optional[str] = None,
        storage: Optional[str] = None
    ):
        """
        Initialize hyperparameter tuner.

        Args:
            algorithm: RL algorithm to tune ('SAC', 'TD3', etc.)
            env_config: Battery environment configuration
            n_trials: Number of trials to run
            n_eval_episodes: Number of episodes for evaluation per trial
            optimization_metric: Metric to optimize ('mean_reward', 'success_rate')
            study_name: Name for the Optuna study
            storage: Database URL for study persistence
        """
        self.algorithm = algorithm
        self.env_config = env_config
        self.n_trials = n_trials
        self.n_eval_episodes = n_eval_episodes
        self.optimization_metric = optimization_metric
        self.study_name = study_name if study_name else f"{algorithm}_tuning"

        # Create Optuna study
        self.study = optuna.create_study(
            study_name=self.study_name,
            direction='maximize',
            sampler=TPESampler(),
            pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=5),
            storage=storage,
            load_if_exists=True
        )

    def _sample_hyperparameters(self, trial: optuna.Trial) -> Dict:
        """
        Sample hyperparameters for the trial.

        Args:
            trial: Optuna trial object

        Returns:
            Dictionary of hyperparameters
        """
        if self.algorithm == 'SAC':
            return {
                'actor_learning_rate': trial.suggest_float('actor_lr', 1e-5, 1e-2, log=True),
                'critic_learning_rate': trial.suggest_float('critic_lr', 1e-5, 1e-2, log=True),
                'alpha_learning_rate': trial.suggest_float('alpha_lr', 1e-5, 1e-2, log=True),
                'gamma': trial.suggest_float('gamma', 0.95, 0.999),
                'tau': trial.suggest_float('tau', 0.001, 0.01, log=True),
                'batch_size': trial.suggest_categorical('batch_size', [64, 128, 256, 512]),
                'actor_hidden_dims': trial.suggest_categorical('hidden_dims',
                    [[128, 128], [256, 256], [512, 512], [256, 128]]),
                'buffer_size': trial.suggest_categorical('buffer_size',
                    [100000, 500000, 1000000]),
            }

        elif self.algorithm == 'TD3':
            return {
                'actor_learning_rate': trial.suggest_float('actor_lr', 1e-5, 1e-2, log=True),
                'critic_learning_rate': trial.suggest_float('critic_lr', 1e-5, 1e-2, log=True),
                'gamma': trial.suggest_float('gamma', 0.95, 0.999),
                'tau': trial.suggest_float('tau', 0.001, 0.01, log=True),
                'batch_size': trial.suggest_categorical('batch_size', [64, 128, 256]),
                'policy_delay': trial.suggest_int('policy_delay', 1, 4),
                'exploration_noise': trial.suggest_float('exploration_noise', 0.05, 0.3),
                'target_policy_noise': trial.suggest_float('target_policy_noise', 0.1, 0.3),
                'actor_hidden_dims': trial.suggest_categorical('hidden_dims',
                    [[128, 128], [256, 256], [512, 512]]),
            }

        else:
            raise ValueError(f"Algorithm {self.algorithm} not supported for tuning")

    def _create_agent(self, hyperparams: Dict, env):
        """
        Create agent with specified hyperparameters.

        Args:
            hyperparams: Dictionary of hyperparameters
            env: Training environment

        Returns:
            Configured agent
        """
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        max_action = float(env.action_space.high[0])

        if self.algorithm == 'SAC':
            config = SACConfig()
            # Update config with hyperparameters
            for key, value in hyperparams.items():
                if hasattr(config, key):
                    setattr(config, key, value)

            agent = SAC(state_dim, action_dim, max_action, config, device='cpu')

        elif self.algorithm == 'TD3':
            config = TD3Config()
            for key, value in hyperparams.items():
                if hasattr(config, key):
                    setattr(config, key, value)

            agent = TD3(state_dim, action_dim, max_action, config, device='cpu')

        else:
            raise ValueError(f"Algorithm {self.algorithm} not supported")

        return agent

    def _objective(self, trial: optuna.Trial) -> float:
        """
        Objective function for Optuna optimization.

        Args:
            trial: Optuna trial

        Returns:
            Objective value (metric to maximize)
        """
        # Sample hyperparameters
        hyperparams = self._sample_hyperparameters(trial)

        # Create environment
        env = BatteryChargingEnv(
            battery_config=self.env_config,
            action_type='continuous',
            max_episode_steps=1000
        )

        # Create agent
        agent = self._create_agent(hyperparams, env)

        # Training loop (short for tuning)
        n_training_episodes = 50  # Reduced for faster tuning

        for episode in range(n_training_episodes):
            state = env.reset()
            done = False

            while not done:
                action = agent.select_action(state, training=True)
                next_state, reward, done, info = env.step(action)

                agent.store_transition(state, action, reward, next_state, done)
                agent.train_step()

                state = next_state

            # Pruning: report intermediate objective
            if episode % 10 == 0:
                eval_reward = self._evaluate_agent(agent, env, n_episodes=3)
                trial.report(eval_reward, episode)

                # Check if trial should be pruned
                if trial.should_prune():
                    raise optuna.TrialPruned()

        # Final evaluation
        final_metric = self._evaluate_agent(agent, env, n_episodes=self.n_eval_episodes)

        return final_metric

    def _evaluate_agent(self, agent, env, n_episodes: int = 10) -> float:
        """
        Evaluate agent performance.

        Args:
            agent: RL agent to evaluate
            env: Evaluation environment
            n_episodes: Number of evaluation episodes

        Returns:
            Evaluation metric value
        """
        rewards = []
        successes = []

        for _ in range(n_episodes):
            state = env.reset()
            episode_reward = 0
            done = False

            while not done:
                action = agent.select_action(state, training=False)
                state, reward, done, info = env.step(action)
                episode_reward += reward

            rewards.append(episode_reward)
            successes.append(1 if info.get('termination_reason') == 'success' else 0)

        if self.optimization_metric == 'mean_reward':
            return np.mean(rewards)
        elif self.optimization_metric == 'success_rate':
            return np.mean(successes) * 100
        else:
            return np.mean(rewards)

    def optimize(self) -> Dict:
        """
        Run hyperparameter optimization.

        Returns:
            Best hyperparameters found
        """
        print(f"Starting hyperparameter optimization for {self.algorithm}")
        print(f"Number of trials: {self.n_trials}")

        self.study.optimize(self._objective, n_trials=self.n_trials)

        print("\n=== Optimization Results ===")
        print(f"Best trial: {self.study.best_trial.number}")
        print(f"Best value: {self.study.best_value:.3f}")
        print("\nBest hyperparameters:")
        for key, value in self.study.best_params.items():
            print(f"  {key}: {value}")

        return self.study.best_params

    def get_optimization_history(self) -> Dict:
        """Get optimization history."""
        trials = self.study.trials

        return {
            'trial_numbers': [t.number for t in trials],
            'values': [t.value for t in trials if t.value is not None],
            'params': [t.params for t in trials],
            'states': [str(t.state) for t in trials],
        }

    def save_study(self, path: str):
        """Save study results."""
        import pickle

        Path(path).parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'wb') as f:
            pickle.dump(self.study, f)

        print(f"Study saved to {path}")

    def plot_optimization_history(self, save_path: Optional[str] = None):
        """Plot optimization history."""
        import matplotlib.pyplot as plt

        history = self.get_optimization_history()

        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Objective value history
        axes[0].plot(history['trial_numbers'], history['values'])
        axes[0].set_xlabel('Trial')
        axes[0].set_ylabel('Objective Value')
        axes[0].set_title('Optimization Progress')
        axes[0].grid(True)

        # Best value so far
        best_values = np.maximum.accumulate(history['values'])
        axes[1].plot(history['trial_numbers'], best_values, color='green')
        axes[1].set_xlabel('Trial')
        axes[1].set_ylabel('Best Objective Value')
        axes[1].set_title('Best Value Evolution')
        axes[1].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()


class CurriculumLearningScheduler:
    """
    Curriculum learning scheduler for progressively increasing task difficulty.

    Gradually increases the difficulty of the battery charging task to
    improve learning efficiency and final performance.
    """

    def __init__(
        self,
        stages: list,
        progress_threshold: float = 0.8,
        min_episodes_per_stage: int = 100
    ):
        """
        Initialize curriculum scheduler.

        Args:
            stages: List of curriculum stages (dicts with difficulty parameters)
            progress_threshold: Success rate threshold to advance to next stage
            min_episodes_per_stage: Minimum episodes before advancing
        """
        self.stages = stages
        self.progress_threshold = progress_threshold
        self.min_episodes_per_stage = min_episodes_per_stage

        self.current_stage = 0
        self.episodes_in_stage = 0
        self.success_buffer = []

    def get_current_stage_config(self) -> Dict:
        """Get configuration for current curriculum stage."""
        return self.stages[self.current_stage]

    def update(self, success: bool) -> bool:
        """
        Update curriculum based on episode outcome.

        Args:
            success: Whether the episode was successful

        Returns:
            True if stage advanced, False otherwise
        """
        self.episodes_in_stage += 1
        self.success_buffer.append(1 if success else 0)

        # Keep buffer at most 50 episodes
        if len(self.success_buffer) > 50:
            self.success_buffer.pop(0)

        # Check if ready to advance
        if self.episodes_in_stage >= self.min_episodes_per_stage:
            success_rate = np.mean(self.success_buffer)

            if success_rate >= self.progress_threshold:
                # Advance to next stage
                if self.current_stage < len(self.stages) - 1:
                    self.current_stage += 1
                    self.episodes_in_stage = 0
                    self.success_buffer = []
                    print(f"\nAdvancing to curriculum stage {self.current_stage + 1}/{len(self.stages)}")
                    print(f"New difficulty: {self.stages[self.current_stage]}")
                    return True

        return False

    def is_final_stage(self) -> bool:
        """Check if on final curriculum stage."""
        return self.current_stage == len(self.stages) - 1

    def get_progress(self) -> float:
        """Get overall curriculum progress [0, 1]."""
        return (self.current_stage + 1) / len(self.stages)
