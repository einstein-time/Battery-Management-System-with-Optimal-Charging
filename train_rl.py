"""
Main script for training RL agents on battery management.

Example usage:
    python train_rl.py --algorithm SAC --episodes 1000 --device cuda
"""

import argparse
import torch
import numpy as np
from pathlib import Path

from battery_rl_system.config.battery_config import BatteryConfig
from battery_rl_system.config.rl_config import BaseRLConfig, SACConfig, DQNConfig, TD3Config, PPOConfig, DDPGConfig
from battery_rl_system.config.training_config import TrainingConfig
from battery_rl_system.environment.battery_env import BatteryChargingEnv
from battery_rl_system.algorithms.sac import SAC
from battery_rl_system.algorithms.dqn import DQN
from battery_rl_system.algorithms.ddpg import DDPG
from battery_rl_system.algorithms.td3 import TD3
from battery_rl_system.algorithms.ppo import PPO
from battery_rl_system.training.rl_trainer import RLTrainer
from battery_rl_system.utils.logger import Logger, TensorBoardLogger


def parse_args():
    parser = argparse.ArgumentParser(description='Train RL agents for battery management')
    parser.add_argument('--algorithm', type=str, default='SAC', choices=['DQN', 'DDPG', 'TD3', 'SAC', 'PPO'],
                       help='RL algorithm to use')
    parser.add_argument('--chemistry', type=str, default='NMC', choices=['NMC', 'LFP', 'NCA'],
                       help='Battery chemistry')
    parser.add_argument('--episodes', type=int, default=1000, help='Number of episodes to train')
    parser.add_argument('--max_steps', type=int, default=1000, help='Max steps per episode')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'],
                       help='Device to use for training')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--log_dir', type=str, default='./logs', help='Directory for logs')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Directory for checkpoints')
    return parser.parse_args()


def create_agent(algorithm: str, state_dim: int, action_dim: int, max_action: float, device: str):
    """Create RL agent based on algorithm choice."""

    if algorithm == 'DQN':
        config = DQNConfig()
        agent = DQN(state_dim, action_dim, config, device)

    elif algorithm == 'DDPG':
        config = DDPGConfig()
        agent = DDPG(state_dim, action_dim, max_action, config, device)

    elif algorithm == 'TD3':
        config = TD3Config()
        agent = TD3(state_dim, action_dim, max_action, config, device)

    elif algorithm == 'SAC':
        config = SACConfig()
        agent = SAC(state_dim, action_dim, max_action, config, device)

    elif algorithm == 'PPO':
        config = PPOConfig()
        agent = PPO(state_dim, action_dim, max_action, config, device)

    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    return agent


def main():
    args = parse_args()

    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Create battery configuration
    battery_config = BatteryConfig(
        chemistry=args.chemistry,
        nominal_capacity=3.0,
        initial_soc=0.5,
        initial_soh=1.0
    )

    # Create environment
    action_type = 'discrete' if args.algorithm == 'DQN' else 'continuous'
    env = BatteryChargingEnv(
        battery_config=battery_config,
        action_type=action_type,
        max_episode_steps=args.max_steps,
        seed=args.seed
    )

    # Get environment dimensions
    state_dim = env.observation_space.shape[0]

    if action_type == 'discrete':
        action_dim = env.action_space.n
        max_action = 1.0
    else:
        action_dim = env.action_space.shape[0]
        max_action = float(env.action_space.high[0])

    # Create agent
    agent = create_agent(args.algorithm, state_dim, action_dim, max_action, args.device)

    # Create training configuration
    training_config = TrainingConfig(
        total_timesteps=args.episodes * args.max_steps,
        max_episode_steps=args.max_steps,
        checkpoint_dir=args.checkpoint_dir
    )

    # Create logger
    logger = TensorBoardLogger(args.log_dir)

    # Create trainer
    trainer = RLTrainer(env, agent, training_config, logger)

    # Train
    print(f"Training {args.algorithm} on {args.chemistry} battery...")
    print(f"State dim: {state_dim}, Action dim: {action_dim}")

    results = trainer.train()

    print("\nTraining completed!")
    print(f"Total episodes: {results['total_episodes']}")
    print(f"Total steps: {results['total_steps']}")
    print(f"Best reward: {results['best_reward']:.2f}")

    # Evaluate
    print("\nEvaluating agent...")
    eval_results = trainer.evaluate(num_episodes=10)

    print(f"Mean reward: {eval_results['mean_reward']:.2f} ± {eval_results['std_reward']:.2f}")
    print(f"Success rate: {eval_results['success_rate']:.1f}%")


if __name__ == '__main__':
    main()
