"""Evaluation metrics for battery management system."""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, List


def compute_soc_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """
    Compute SOC estimation metrics.

    Args:
        predictions: SOC predictions
        targets: Ground truth SOC

    Returns:
        Dictionary of metrics
    """
    rmse = np.sqrt(mean_squared_error(targets, predictions))
    mae = mean_absolute_error(targets, predictions)
    max_error = np.max(np.abs(targets - predictions))
    mape = np.mean(np.abs((targets - predictions) / (targets + 1e-8))) * 100

    return {
        'rmse': rmse,
        'mae': mae,
        'max_error': max_error,
        'mape': mape,
    }


def compute_soh_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """
    Compute SOH prediction metrics.

    Args:
        predictions: SOH predictions
        targets: Ground truth SOH

    Returns:
        Dictionary of metrics
    """
    rmse = np.sqrt(mean_squared_error(targets, predictions))
    mae = mean_absolute_error(targets, predictions)
    r2 = r2_score(targets, predictions)
    max_error = np.max(np.abs(targets - predictions))

    return {
        'rmse': rmse,
        'mae': mae,
        'r2_score': r2,
        'max_error': max_error,
    }


def compute_rl_metrics(episode_rewards: List[float], episode_lengths: List[int],
                      successes: List[bool], degradations: List[float],
                      safety_violations: List[int]) -> Dict[str, float]:
    """
    Compute RL performance metrics.

    Args:
        episode_rewards: List of episode rewards
        episode_lengths: List of episode lengths
        successes: List of success flags
        degradations: List of capacity fade values
        safety_violations: List of violation counts

    Returns:
        Dictionary of metrics
    """
    return {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'mean_length': np.mean(episode_lengths),
        'success_rate': np.mean(successes) * 100,
        'mean_degradation': np.mean(degradations),
        'mean_violations': np.mean(safety_violations),
        'violation_rate': np.mean([v > 0 for v in safety_violations]) * 100,
    }


def compute_charging_efficiency(energy_charged: float, energy_consumed: float) -> float:
    """Compute charging efficiency."""
    return (energy_charged / (energy_consumed + 1e-8)) * 100


def compute_lifetime_improvement(baseline_soh: float, optimized_soh: float) -> float:
    """Compute lifetime improvement percentage."""
    baseline_degradation = 1 - baseline_soh
    optimized_degradation = 1 - optimized_soh
    improvement = ((baseline_degradation - optimized_degradation) / (baseline_degradation + 1e-8)) * 100
    return improvement
