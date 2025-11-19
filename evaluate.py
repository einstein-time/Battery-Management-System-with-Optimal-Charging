"""
Evaluate trained RL agents and estimation models.

Example usage:
    python evaluate.py --algorithm SAC --checkpoint ./checkpoints/best_model.pt
"""

import argparse
import torch
import numpy as np

from battery_rl_system.config.battery_config import BatteryConfig
from battery_rl_system.environment.battery_env import BatteryChargingEnv
from battery_rl_system.algorithms.sac import SAC
from battery_rl_system.algorithms.dqn import DQN
from battery_rl_system.evaluation.evaluator import BatteryRLEvaluator
from battery_rl_system.visualization.plots import plot_soc_trajectory, plot_battery_state


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate battery management system')
    parser.add_argument('--algorithm', type=str, default='SAC', choices=['DQN', 'DDPG', 'TD3', 'SAC', 'PPO'])
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--num_episodes', type=int, default=100, help='Number of evaluation episodes')
    parser.add_argument('--chemistry', type=str, default='NMC', choices=['NMC', 'LFP', 'NCA'])
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--visualize', action='store_true', help='Generate visualization plots')
    parser.add_argument('--output_dir', type=str, default='./results', help='Output directory')
    return parser.parse_args()


def main():
    args = parse_args()

    # Create environment
    battery_config = BatteryConfig(chemistry=args.chemistry)
    action_type = 'discrete' if args.algorithm == 'DQN' else 'continuous'

    env = BatteryChargingEnv(battery_config=battery_config, action_type=action_type)

    # Create agent
    state_dim = env.observation_space.shape[0]

    if action_type == 'discrete':
        action_dim = env.action_space.n
        max_action = 1.0
    else:
        action_dim = env.action_space.shape[0]
        max_action = float(env.action_space.high[0])

    # Load agent
    if args.algorithm == 'SAC':
        from battery_rl_system.config.rl_config import SACConfig
        agent = SAC(state_dim, action_dim, max_action, SACConfig(), args.device)
    elif args.algorithm == 'DQN':
        from battery_rl_system.config.rl_config import DQNConfig
        agent = DQN(state_dim, action_dim, DQNConfig(), args.device)

    agent.load(args.checkpoint)
    print(f"Loaded checkpoint from {args.checkpoint}")

    # Evaluate
    print(f"Evaluating {args.algorithm} on {args.chemistry} battery...")
    evaluator = BatteryRLEvaluator(env, agent)

    results = evaluator.evaluate(num_episodes=args.num_episodes)

    # Print results
    print("\n=== Evaluation Results ===")
    for scenario_name, metrics in results.items():
        print(f"\nScenario: {scenario_name}")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.3f}")

    # Save results
    import os
    os.makedirs(args.output_dir, exist_ok=True)
    evaluator.results = results
    evaluator.save_results(f"{args.output_dir}/evaluation_results.json")
    print(f"\nResults saved to {args.output_dir}/evaluation_results.json")

    # Visualization
    if args.visualize:
        print("\nGenerating visualizations...")
        state = env.reset()
        history = {'time': [], 'soc': [], 'voltage': [], 'current': [], 'temperature': []}

        for step in range(500):
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)

            history['time'].append(step)
            history['soc'].append(info['soc'])
            history['voltage'].append(info['voltage'])
            history['current'].append(info['current'])
            history['temperature'].append(info['temperature'])

            if done:
                break

        # Convert to arrays
        for key in history:
            history[key] = np.array(history[key])

        # Plot
        plot_battery_state(history, save_path=f"{args.output_dir}/battery_state.png")
        plot_soc_trajectory(history['time'], history['soc'], info['target_soc'],
                          history['voltage'], save_path=f"{args.output_dir}/soc_trajectory.png")

        print(f"Plots saved to {args.output_dir}/")


if __name__ == '__main__':
    main()
