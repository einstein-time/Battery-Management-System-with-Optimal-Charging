"""Plotting functions for battery RL system."""

import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional
import seaborn as sns

sns.set_style('whitegrid')


def plot_training_curves(metrics: Dict[str, List[float]], save_path: Optional[str] = None):
    """Plot training curves."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    if 'episode_reward' in metrics:
        axes[0, 0].plot(metrics['episode_reward'])
        axes[0, 0].set_title('Episode Reward')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')

    if 'loss' in metrics:
        axes[0, 1].plot(metrics['loss'])
        axes[0, 1].set_title('Loss')
        axes[0, 1].set_xlabel('Step')
        axes[0, 1].set_ylabel('Loss')

    if 'q_value' in metrics:
        axes[1, 0].plot(metrics['q_value'])
        axes[1, 0].set_title('Q-Value')
        axes[1, 0].set_xlabel('Step')
        axes[1, 0].set_ylabel('Q-Value')

    if 'epsilon' in metrics:
        axes[1, 1].plot(metrics['epsilon'])
        axes[1, 1].set_title('Exploration (Epsilon)')
        axes[1, 1].set_xlabel('Step')
        axes[1, 1].set_ylabel('Epsilon')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def plot_soc_trajectory(time: np.ndarray, soc: np.ndarray, target_soc: float,
                       voltage: Optional[np.ndarray] = None, save_path: Optional[str] = None):
    """Plot SOC trajectory over time."""
    fig, axes = plt.subplots(2 if voltage is not None else 1, 1, figsize=(12, 8 if voltage is not None else 5))

    if voltage is not None:
        ax1, ax2 = axes
    else:
        ax1 = axes

    ax1.plot(time, soc, label='SOC', linewidth=2)
    ax1.axhline(y=target_soc, color='r', linestyle='--', label='Target SOC')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('SOC')
    ax1.set_title('State of Charge Evolution')
    ax1.legend()
    ax1.grid(True)

    if voltage is not None:
        ax2.plot(time, voltage, label='Voltage', color='orange', linewidth=2)
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Voltage (V)')
        ax2.set_title('Battery Voltage')
        ax2.legend()
        ax2.grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def plot_battery_state(history: Dict[str, np.ndarray], save_path: Optional[str] = None):
    """Plot battery state variables."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    time = history.get('time', np.arange(len(history['soc'])))

    axes[0, 0].plot(time, history['soc'])
    axes[0, 0].set_title('State of Charge')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('SOC')

    axes[0, 1].plot(time, history['voltage'])
    axes[0, 1].set_title('Voltage')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Voltage (V)')

    axes[1, 0].plot(time, history['current'])
    axes[1, 0].set_title('Current')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Current (A)')
    axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.3)

    axes[1, 1].plot(time, np.array(history['temperature']) - 273.15)
    axes[1, 1].set_title('Temperature')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('Temperature (°C)')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def plot_reward_components(reward_history: List[Dict[str, float]], save_path: Optional[str] = None):
    """Plot reward components over time."""
    components = list(reward_history[0].keys())

    fig, axes = plt.subplots(len(components), 1, figsize=(12, 3 * len(components)))

    for i, component in enumerate(components):
        values = [r[component] for r in reward_history]
        axes[i].plot(values)
        axes[i].set_title(f'Reward Component: {component}')
        axes[i].set_xlabel('Step')
        axes[i].set_ylabel('Value')
        axes[i].grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def plot_comparison(results: Dict[str, Dict], metric: str, save_path: Optional[str] = None):
    """Compare multiple algorithms."""
    algorithms = list(results.keys())
    values = [results[alg][metric] for alg in algorithms]

    plt.figure(figsize=(10, 6))
    plt.bar(algorithms, values)
    plt.title(f'Comparison: {metric}')
    plt.ylabel(metric)
    plt.xticks(rotation=45)
    plt.grid(True, axis='y')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
