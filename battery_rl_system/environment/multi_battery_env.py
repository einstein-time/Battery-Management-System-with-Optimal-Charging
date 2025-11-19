"""
Multi-battery environment for battery pack management.

This environment simulates managing multiple batteries simultaneously,
handling cell balancing, thermal management, and coordinated charging.
"""

import gym
from gym import spaces
import numpy as np
from typing import Dict, List, Optional, Tuple

from ..models.battery_physics import BatteryCell, BatteryPack
from ..config.battery_config import BatteryConfig
from .battery_env import MultiObjectiveReward


class MultiBatteryEnv(gym.Env):
    """
    Environment for managing multiple battery cells or packs.

    This environment is useful for:
    - Cell balancing strategies
    - Thermal management across pack
    - Coordinated charging optimization
    - Grid-scale energy storage

    State Space:
    For each battery:
    - SOC, SOH, voltage, temperature, current
    Plus global:
    - Time of day, electricity price, total power

    Action Space:
    For each battery:
    - Individual current setpoint
    Or:
    - Power distribution weights
    """

    def __init__(
        self,
        battery_config: BatteryConfig,
        num_batteries: int = 4,
        action_type: str = 'continuous',
        max_episode_steps: int = 1000,
        total_power_limit: float = 10.0,  # kW
        require_balancing: bool = True,
        seed: Optional[int] = None
    ):
        """
        Initialize multi-battery environment.

        Args:
            battery_config: Configuration for individual batteries
            num_batteries: Number of batteries to manage
            action_type: 'continuous' or 'discrete'
            max_episode_steps: Maximum steps per episode
            total_power_limit: Total power limit for all batteries (kW)
            require_balancing: Penalize SOC imbalance
            seed: Random seed
        """
        super().__init__()

        self.battery_config = battery_config
        self.num_batteries = num_batteries
        self.action_type = action_type
        self.max_episode_steps = max_episode_steps
        self.total_power_limit = total_power_limit
        self.require_balancing = require_balancing

        # Initialize batteries with slight variations
        self.batteries: List[BatteryCell] = []
        for i in range(num_batteries):
            # Add variation in initial conditions
            config_variant = BatteryConfig(
                chemistry=battery_config.chemistry,
                nominal_capacity=battery_config.nominal_capacity * np.random.uniform(0.95, 1.05),
                initial_soc=battery_config.initial_soc + np.random.uniform(-0.05, 0.05),
                initial_soh=battery_config.initial_soh + np.random.uniform(-0.02, 0.02),
            )
            battery = BatteryCell(config_variant)
            self.batteries.append(battery)

        self.params = battery_config.get_chemistry_params()

        # Observation space: [num_batteries * 5 (soc, soh, voltage, temp, current) + 3 (time, price, total_power)]
        obs_dim = num_batteries * 5 + 3
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )

        # Action space: current for each battery
        if action_type == 'continuous':
            self.action_space = spaces.Box(
                low=-self.params.i_max_charge,
                high=self.params.i_max_discharge,
                shape=(num_batteries,),
                dtype=np.float32
            )
        else:
            # Discrete: 5 actions per battery
            self.action_space = spaces.MultiDiscrete([5] * num_batteries)

        # Episode state
        self.steps = 0
        self.time_of_day = 0.0
        self.target_total_soc = 0.8

        # Electricity pricing
        self.electricity_price_schedule = self._generate_price_schedule()

        # Tracking
        self.episode_reward = 0.0
        self.episode_energy = 0.0
        self.episode_cost = 0.0

        if seed is not None:
            self.seed(seed)

    def _generate_price_schedule(self) -> np.ndarray:
        """Generate 24-hour electricity price schedule."""
        prices = np.zeros(24)
        prices[0:7] = 0.3
        prices[7:10] = 1.0
        prices[10:17] = 0.6
        prices[17:21] = 1.0
        prices[21:24] = 0.3
        prices += np.random.normal(0, 0.05, 24)
        prices = np.clip(prices, 0.1, 1.2)
        return prices

    def _get_electricity_price(self) -> float:
        """Get current electricity price."""
        hour = int(self.time_of_day) % 24
        return float(self.electricity_price_schedule[hour])

    def _get_observation(self) -> np.ndarray:
        """Get current observation for all batteries."""
        obs = []

        for battery in self.batteries:
            state = battery.get_state()
            obs.extend([
                state.soc,
                state.soh,
                state.voltage / self.params.v_max,  # Normalize
                (state.temperature - 273.15) / 100,  # Normalize
                state.current / self.params.i_max_discharge  # Normalize
            ])

        # Global features
        total_power = sum(b.power for b in self.batteries)
        obs.extend([
            self.time_of_day / 24,
            self._get_electricity_price(),
            total_power / (self.total_power_limit * 1000)  # Normalize
        ])

        return np.array(obs, dtype=np.float32)

    def _compute_reward(self, currents: np.ndarray) -> Tuple[float, Dict]:
        """
        Compute multi-objective reward for multi-battery system.

        Args:
            currents: Applied currents for each battery

        Returns:
            Total reward and reward breakdown
        """
        reward = 0.0
        info = {}

        # Get states
        states = [battery.get_state() for battery in self.batteries]
        socs = np.array([s.soc for s in states])
        sohs = np.array([s.soh for s in states])
        temps = np.array([s.temperature for s in states])

        # 1. Progress toward target total SOC
        avg_soc = np.mean(socs)
        soc_error = abs(avg_soc - self.target_total_soc)

        if soc_error < 0.02:
            progress_reward = 10.0
        else:
            progress_reward = -soc_error * 5

        reward += progress_reward
        info['progress_reward'] = progress_reward

        # 2. SOC balancing (all batteries should have similar SOC)
        if self.require_balancing:
            soc_std = np.std(socs)
            balancing_reward = -soc_std * 20

            reward += balancing_reward
            info['balancing_reward'] = balancing_reward
        else:
            info['balancing_reward'] = 0.0

        # 3. Temperature balancing
        temp_std = np.std(temps)
        temp_reward = -temp_std * 0.5

        reward += temp_reward
        info['temp_reward'] = temp_reward

        # 4. Power limit compliance
        total_power = sum(abs(battery.power) for battery in self.batteries)
        power_limit = self.total_power_limit * 1000  # Convert to W

        if total_power > power_limit:
            power_penalty = -(total_power - power_limit) * 0.1
        else:
            power_penalty = 0.0

        reward += power_penalty
        info['power_penalty'] = power_penalty

        # 5. Degradation penalty
        avg_degradation = np.mean([s.capacity_fade for s in states])
        degradation_penalty = -avg_degradation * 1000

        reward += degradation_penalty
        info['degradation_penalty'] = degradation_penalty

        # 6. Safety violations
        total_violations = sum(len(s.violations) for s in states)
        if total_violations > 0:
            safety_penalty = -total_violations * 50.0
        else:
            safety_penalty = 0.0

        reward += safety_penalty
        info['safety_penalty'] = safety_penalty

        # 7. Electricity cost
        price = self._get_electricity_price()
        energy = total_power * self.battery_config.dt / 3600  # Wh
        cost = energy * price * 0.001

        if np.any(currents < 0):  # Charging
            cost_penalty = -cost
        else:
            cost_penalty = 0.0

        reward += cost_penalty
        info['cost_penalty'] = cost_penalty

        # 8. Time penalty
        time_penalty = -0.1
        reward += time_penalty
        info['time_penalty'] = time_penalty

        return reward, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one step.

        Args:
            action: Actions for all batteries

        Returns:
            observation, reward, done, info
        """
        # Convert discrete actions if needed
        if self.action_type == 'discrete':
            action_map = {
                0: 0.0,
                1: -self.params.i_max_charge * 0.2,
                2: -self.params.i_max_charge * 0.5,
                3: -self.params.i_max_charge * 1.0,
                4: self.params.i_max_discharge * 0.5,
            }
            currents = np.array([action_map[a] for a in action])
        else:
            currents = np.array(action)

        # Apply power limit (scale currents if needed)
        total_power = sum(abs(currents[i] * self.batteries[i].voltage) for i in range(self.num_batteries))
        power_limit = self.total_power_limit * 1000

        if total_power > power_limit:
            scale_factor = power_limit / total_power
            currents *= scale_factor

        # Step each battery
        states = []
        for i, battery in enumerate(self.batteries):
            state = battery.step(currents[i])
            states.append(state)

        # Update time
        self.time_of_day = (self.time_of_day + self.battery_config.dt / 3600) % 24
        self.steps += 1

        # Compute reward
        reward, reward_info = self._compute_reward(currents)
        self.episode_reward += reward

        # Check termination
        avg_soc = np.mean([s.soc for s in states])
        soc_error = abs(avg_soc - self.target_total_soc)

        done = False
        termination_reason = None

        if soc_error < 0.02:
            done = True
            termination_reason = 'success'
        elif any(len(s.violations) > 0 for s in states):
            done = True
            termination_reason = 'safety_violation'
        elif self.steps >= self.max_episode_steps:
            done = True
            termination_reason = 'timeout'

        # Get observation
        observation = self._get_observation()

        # Info
        info = {
            'socs': [s.soc for s in states],
            'sohs': [s.soh for s in states],
            'temperatures': [s.temperature for s in states],
            'currents': currents.tolist(),
            'avg_soc': avg_soc,
            'avg_soh': np.mean([s.soh for s in states]),
            'soc_std': np.std([s.soc for s in states]),
            'total_power': sum(s.power for s in states),
            'reward_breakdown': reward_info,
            'episode_reward': self.episode_reward,
            'termination_reason': termination_reason,
        }

        return observation, reward, done, info

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> np.ndarray:
        """Reset environment."""
        if seed is not None:
            self.seed(seed)

        # Reset counters
        self.steps = 0
        self.episode_reward = 0.0
        self.episode_energy = 0.0
        self.episode_cost = 0.0

        # Reset batteries with variations
        for battery in self.batteries:
            initial_soc = np.random.uniform(0.2, 0.4)
            initial_soh = np.random.uniform(0.9, 1.0)
            battery.reset(soc=initial_soc, soh=initial_soh)

        # Random time
        self.time_of_day = np.random.uniform(0, 24)

        # Random target
        self.target_total_soc = np.random.uniform(0.7, 0.9)

        # New price schedule
        self.electricity_price_schedule = self._generate_price_schedule()

        return self._get_observation()

    def seed(self, seed: Optional[int] = None) -> List[int]:
        """Set random seed."""
        np.random.seed(seed)
        return [seed]

    def render(self, mode: str = 'human'):
        """Render environment state."""
        states = [battery.get_state() for battery in self.batteries]

        print(f"\n=== Multi-Battery Environment ===")
        print(f"Step: {self.steps}/{self.max_episode_steps}")
        print(f"Time: {self.time_of_day:.1f}h, Price: {self._get_electricity_price():.3f}")

        for i, state in enumerate(states):
            print(f"Battery {i}: SOC={state.soc:.3f}, SOH={state.soh:.3f}, "
                  f"T={state.temperature-273.15:.1f}°C, I={state.current:.2f}A")

        avg_soc = np.mean([s.soc for s in states])
        print(f"Average SOC: {avg_soc:.3f} (Target: {self.target_total_soc:.3f})")
        print(f"SOC Std: {np.std([s.soc for s in states]):.4f}")
        print(f"Total Power: {sum(s.power for s in states):.2f}W")
        print(f"Episode Reward: {self.episode_reward:.2f}")
        print("=" * 40)
