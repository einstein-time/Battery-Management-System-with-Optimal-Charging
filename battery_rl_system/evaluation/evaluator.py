"""Comprehensive evaluator for battery RL system."""

import numpy as np
from typing import Dict, List
from pathlib import Path


class BatteryRLEvaluator:
    """Evaluator for battery management RL agents."""

    def __init__(self, env, agent):
        self.env = env
        self.agent = agent
        self.results = {}

    def evaluate(self, num_episodes: int = 100, test_scenarios: List[Dict] = None) -> Dict:
        """
        Comprehensive evaluation.

        Args:
            num_episodes: Number of episodes to evaluate
            test_scenarios: List of test scenarios

        Returns:
            Evaluation results
        """
        if test_scenarios is None:
            test_scenarios = [
                {'name': 'standard', 'initial_soc': 0.3, 'target_soc': 0.8},
                {'name': 'fast_charge', 'initial_soc': 0.2, 'target_soc': 0.9},
                {'name': 'aged_battery', 'initial_soc': 0.3, 'target_soc': 0.8, 'initial_soh': 0.7},
            ]

        all_results = {}

        for scenario in test_scenarios:
            scenario_results = self._evaluate_scenario(scenario, num_episodes)
            all_results[scenario['name']] = scenario_results

        return all_results

    def _evaluate_scenario(self, scenario: Dict, num_episodes: int) -> Dict:
        """Evaluate on a specific scenario."""
        rewards, lengths, successes, degradations, violations = [], [], [], [], []

        for _ in range(num_episodes):
            state = self.env.reset(options=scenario)
            episode_reward = 0
            episode_length = 0
            done = False

            while not done:
                action = self.agent.select_action(state, training=False)
                state, reward, done, info = self.env.step(action)
                episode_reward += reward
                episode_length += 1

            rewards.append(episode_reward)
            lengths.append(episode_length)
            successes.append(info.get('termination_reason') == 'success')
            degradations.append(info.get('episode_degradation', 0))
            violations.append(info.get('episode_violations', 0))

        from .metrics import compute_rl_metrics
        metrics = compute_rl_metrics(rewards, lengths, successes, degradations, violations)

        return metrics

    def save_results(self, path: str):
        """Save evaluation results."""
        import json
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'w') as f:
            json.dump(self.results, f, indent=2)
