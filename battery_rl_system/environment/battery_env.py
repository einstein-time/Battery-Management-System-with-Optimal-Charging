"""
Battery charging environment for reinforcement learning.

This module implements a Gym-compatible environment for battery charging optimization
with multi-objective rewards, safety constraints, and realistic battery dynamics.
"""

import gym
from gym import spaces
import numpy as np
from typing import Dict, Optional, Tuple, List, Any
from dataclasses import dataclass

from ..models.battery_physics import BatteryCell, BatteryState
from ..config.battery_config import BatteryConfig


@dataclass
class MultiObjectiveReward:
    """Container for multi-objective reward components."""

    progress: float = 0.0  # Progress toward target SOC
    efficiency: float = 0.0  # Energy efficiency
    degradation: float = 0.0  # Degradation penalty
    safety: float = 0.0  # Safety violation penalty
    cost: float = 0.0  # Electricity cost penalty
    time: float = 0.0  # Time penalty
    temperature: float = 0.0  # Temperature management reward

    def total(self, weights: Optional[Dict[str, float]] = None) -> float:
        """Calculate weighted total reward."""
        if weights is None:
            weights = {
                'progress': 1.0,
                'efficiency': 0.5,
                'degradation': 2.0,
                'safety': 10.0,
                'cost': 0.3,
                'time': 0.1,
                'temperature': 0.5,
            }

        total = (
            weights.get('progress', 1.0) * self.progress +
            weights.get('efficiency', 0.5) * self.efficiency +
            weights.get('degradation', 2.0) * self.degradation +
            weights.get('safety', 10.0) * self.safety +
            weights.get('cost', 0.3) * self.cost +
            weights.get('time', 0.1) * self.time +
            weights.get('temperature', 0.5) * self.temperature
        )

        return total

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            'progress': self.progress,
            'efficiency': self.efficiency,
            'degradation': self.degradation,
            'safety': self.safety,
            'cost': self.cost,
            'time': self.time,
            'temperature': self.temperature,
        }


class BatteryChargingEnv(gym.Env):
    """
    Gym environment for battery charging optimization.

    State Space (9 dimensions):
    - SOC: [0, 1]
    - SOH: [0, 1]
    - Voltage: [V_min, V_max] normalized
    - Temperature: [T_min, T_max] normalized
    - Time of day: [0, 24] hours
    - Electricity price: [0, 1] normalized
    - Target SOC: [0, 1]
    - Previous current: normalized
    - Steps remaining: normalized

    Action Space:
    - Discrete: {idle, slow charge, normal charge, fast charge, discharge}
    - Continuous: Current in [-I_max_charge, I_max_discharge]

    Reward:
    Multi-objective combining:
    - Progress to target SOC
    - Energy efficiency
    - Degradation minimization
    - Safety compliance
    - Cost optimization
    - Time minimization
    - Temperature management

    Episode Termination:
    - Target SOC reached (success)
    - Safety violation (failure)
    - Maximum steps exceeded (timeout)
    """

    metadata = {'render.modes': ['human', 'rgb_array']}

    def __init__(
        self,
        battery_config: Optional[BatteryConfig] = None,
        action_type: str = 'continuous',
        max_episode_steps: int = 1000,
        target_soc_range: Tuple[float, float] = (0.7, 0.9),
        initial_soc_range: Tuple[float, float] = (0.2, 0.4),
        initial_soh_range: Tuple[float, float] = (0.9, 1.0),
        reward_weights: Optional[Dict[str, float]] = None,
        use_time_of_day_pricing: bool = True,
        terminate_on_violation: bool = True,
        seed: Optional[int] = None
    ):
        """
        Initialize battery charging environment.

        Args:
            battery_config: Battery configuration
            action_type: 'discrete' or 'continuous'
            max_episode_steps: Maximum steps per episode
            target_soc_range: Range for random target SOC
            initial_soc_range: Range for random initial SOC
            initial_soh_range: Range for random initial SOH
            reward_weights: Weights for multi-objective reward
            use_time_of_day_pricing: Use variable electricity pricing
            terminate_on_violation: End episode on safety violation
            seed: Random seed
        """
        super().__init__()

        # Configuration
        if battery_config is None:
            battery_config = BatteryConfig()

        self.battery_config = battery_config
        self.action_type = action_type
        self.max_episode_steps = max_episode_steps
        self.target_soc_range = target_soc_range
        self.initial_soc_range = initial_soc_range
        self.initial_soh_range = initial_soh_range
        self.reward_weights = reward_weights
        self.use_time_of_day_pricing = use_time_of_day_pricing
        self.terminate_on_violation = terminate_on_violation

        # Initialize battery
        self.battery = BatteryCell(battery_config)
        self.params = battery_config.get_chemistry_params()

        # Define observation space
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0, 0, 0, -1, 0], dtype=np.float32),
            high=np.array([1, 1, 1, 1, 24, 1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32
        )

        # Define action space
        if action_type == 'discrete':
            self.action_space = spaces.Discrete(5)
            # Action mapping: 0=idle, 1=slow, 2=normal, 3=fast, 4=discharge
            self.action_map = {
                0: 0.0,  # Idle
                1: -self.params.i_max_charge * 0.2,  # Slow charge (0.2C)
                2: -self.params.i_max_charge * 0.5,  # Normal charge (0.5C)
                3: -self.params.i_max_charge * 1.0,  # Fast charge (1.0C)
                4: self.params.i_max_discharge * 0.5,  # Discharge
            }
        else:  # continuous
            self.action_space = spaces.Box(
                low=np.array([-self.params.i_max_charge], dtype=np.float32),
                high=np.array([self.params.i_max_discharge], dtype=np.float32),
                dtype=np.float32
            )

        # Episode state
        self.steps = 0
        self.target_soc = 0.8
        self.time_of_day = 0.0
        self.previous_current = 0.0

        # Electricity pricing
        self.electricity_price_schedule = self._generate_price_schedule()

        # Tracking
        self.episode_reward = 0.0
        self.episode_degradation = 0.0
        self.episode_violations = 0
        self.episode_energy_charged = 0.0
        self.episode_cost = 0.0

        # Random seed
        if seed is not None:
            self.seed(seed)

    def _generate_price_schedule(self) -> np.ndarray:
        """
        Generate 24-hour electricity price schedule.

        Typical pattern:
        - Off-peak (0-7h, 21-24h): Low price (0.3)
        - Morning peak (7-10h): High price (1.0)
        - Midday (10-17h): Medium price (0.6)
        - Evening peak (17-21h): High price (1.0)
        """
        prices = np.zeros(24)

        # Off-peak
        prices[0:7] = 0.3
        prices[21:24] = 0.3

        # Morning peak
        prices[7:10] = 1.0

        # Midday
        prices[10:17] = 0.6

        # Evening peak
        prices[17:21] = 1.0

        # Add small random variation
        if self.use_time_of_day_pricing:
            prices += np.random.normal(0, 0.05, 24)
            prices = np.clip(prices, 0.1, 1.2)

        return prices

    def _get_electricity_price(self) -> float:
        """Get current electricity price based on time of day."""
        hour = int(self.time_of_day) % 24
        return float(self.electricity_price_schedule[hour])

    def _compute_reward(
        self,
        state: BatteryState,
        action_current: float,
        previous_soc: float
    ) -> Tuple[float, MultiObjectiveReward]:
        """
        Compute multi-objective reward.

        Args:
            state: Current battery state
            action_current: Applied current
            previous_soc: SOC before this step

        Returns:
            Total reward and reward breakdown
        """
        reward_components = MultiObjectiveReward()

        # 1. Progress toward target SOC
        soc_error = abs(state.soc - self.target_soc)
        previous_error = abs(previous_soc - self.target_soc)

        if soc_error < 0.02:  # Within 2% of target
            reward_components.progress = 10.0  # Large reward for success
        else:
            # Reward for reducing error
            improvement = previous_error - soc_error
            reward_components.progress = improvement * 50 - soc_error * 2

        # 2. Energy efficiency
        if action_current != 0:
            # Efficiency = useful energy / total energy
            # Higher voltage drop = lower efficiency
            ocv = self.battery._compute_ocv(state.soc)
            efficiency = abs(state.voltage) / (abs(ocv) + 1e-6)
            reward_components.efficiency = (efficiency - 0.8) * 2  # Normalize around 0.8
        else:
            reward_components.efficiency = 0.0

        # 3. Degradation penalty
        # Penalize capacity fade and resistance growth
        degradation_rate = state.capacity_fade - previous_soc * 0  # Use absolute degradation
        reward_components.degradation = -degradation_rate * 1000

        # Additional penalty for high degradation mechanisms
        if state.lithium_plating > 0:
            reward_components.degradation -= state.lithium_plating * 100

        if state.sei_thickness > 100:  # nm
            reward_components.degradation -= 0.1

        # 4. Safety violations
        if state.violations:
            reward_components.safety = -50.0  # Very large penalty
            self.episode_violations += 1
        else:
            reward_components.safety = 0.0

        # 5. Electricity cost
        price = self._get_electricity_price()

        if action_current < 0:  # Charging
            # Cost = power * time * price
            energy = abs(state.power * self.battery_config.dt / 3600)  # Wh
            cost = energy * price * 0.001  # Normalize
            reward_components.cost = -cost
            self.episode_cost += cost
        else:
            reward_components.cost = 0.0

        # 6. Time penalty (encourage faster completion)
        reward_components.time = -0.1

        # 7. Temperature management
        # Penalize extreme temperatures
        temp_optimal = self.params.temp_optimal
        temp_deviation = abs(state.temperature - temp_optimal)

        if temp_deviation < 5:  # Within 5K of optimal
            reward_components.temperature = 0.5
        elif temp_deviation < 10:
            reward_components.temperature = 0.0
        else:
            reward_components.temperature = -temp_deviation * 0.1

        # Compute total reward
        total_reward = reward_components.total(self.reward_weights)

        return total_reward, reward_components

    def _get_observation(self) -> np.ndarray:
        """
        Get current observation.

        Returns:
            Observation array [soc, soh, voltage, temp, time, price, target, prev_current, steps_remaining]
        """
        state = self.battery.get_state()

        # Normalize values
        voltage_norm = (state.voltage - self.params.v_min) / (self.params.v_max - self.params.v_min)
        temp_norm = (state.temperature - self.params.temp_min) / (self.params.temp_max - self.params.temp_min)
        current_norm = self.previous_current / self.params.i_max_discharge
        steps_remaining_norm = (self.max_episode_steps - self.steps) / self.max_episode_steps

        obs = np.array([
            state.soc,
            state.soh,
            voltage_norm,
            temp_norm,
            self.time_of_day,
            self._get_electricity_price(),
            self.target_soc,
            current_norm,
            steps_remaining_norm
        ], dtype=np.float32)

        return obs

    def _check_termination(self, state: BatteryState) -> Tuple[bool, str]:
        """
        Check if episode should terminate.

        Returns:
            (done, termination_reason)
        """
        # Success: Reached target SOC
        soc_error = abs(state.soc - self.target_soc)
        if soc_error < 0.02:  # Within 2%
            return True, 'success'

        # Failure: Safety violation
        if self.terminate_on_violation and state.violations:
            return True, 'safety_violation'

        # Timeout: Max steps reached
        if self.steps >= self.max_episode_steps:
            return True, 'timeout'

        return False, ''

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one step in the environment.

        Args:
            action: Action to take (int for discrete, array for continuous)

        Returns:
            observation, reward, done, info
        """
        # Convert action to current
        if self.action_type == 'discrete':
            action_current = self.action_map[action]
        else:
            action_current = float(action[0])

        # Store previous state
        previous_soc = self.battery.soc

        # Simulate battery
        state = self.battery.step(action_current)

        # Update environment state
        self.time_of_day = (self.time_of_day + self.battery_config.dt / 3600) % 24
        self.previous_current = action_current
        self.steps += 1

        # Track energy
        if action_current < 0:
            self.episode_energy_charged += abs(state.power * self.battery_config.dt / 3600)

        # Compute reward
        reward, reward_components = self._compute_reward(state, action_current, previous_soc)
        self.episode_reward += reward
        self.episode_degradation = state.capacity_fade

        # Check termination
        done, termination_reason = self._check_termination(state)

        # Get observation
        observation = self._get_observation()

        # Info dictionary
        info = {
            'soc': state.soc,
            'soh': state.soh,
            'voltage': state.voltage,
            'temperature': state.temperature,
            'current': action_current,
            'power': state.power,
            'violations': state.violations,
            'target_soc': self.target_soc,
            'soc_error': abs(state.soc - self.target_soc),
            'reward_breakdown': reward_components.to_dict(),
            'episode_reward': self.episode_reward,
            'episode_degradation': self.episode_degradation,
            'episode_violations': self.episode_violations,
            'episode_energy': self.episode_energy_charged,
            'episode_cost': self.episode_cost,
            'electricity_price': self._get_electricity_price(),
            'time_of_day': self.time_of_day,
            'steps': self.steps,
            'termination_reason': termination_reason if done else None,
        }

        return observation, reward, done, info

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> np.ndarray:
        """
        Reset environment to initial state.

        Args:
            seed: Random seed
            options: Optional configuration overrides

        Returns:
            Initial observation
        """
        if seed is not None:
            self.seed(seed)

        # Reset episode counters
        self.steps = 0
        self.episode_reward = 0.0
        self.episode_degradation = 0.0
        self.episode_violations = 0
        self.episode_energy_charged = 0.0
        self.episode_cost = 0.0
        self.previous_current = 0.0

        # Random initial conditions
        if options and 'initial_soc' in options:
            initial_soc = options['initial_soc']
        else:
            initial_soc = np.random.uniform(*self.initial_soc_range)

        if options and 'initial_soh' in options:
            initial_soh = options['initial_soh']
        else:
            initial_soh = np.random.uniform(*self.initial_soh_range)

        if options and 'target_soc' in options:
            self.target_soc = options['target_soc']
        else:
            self.target_soc = np.random.uniform(*self.target_soc_range)

        # Reset battery
        self.battery.reset(
            soc=initial_soc,
            soh=initial_soh,
            temperature=self.battery_config.initial_temperature,
            reset_degradation=False
        )

        # Random time of day
        self.time_of_day = np.random.uniform(0, 24)

        # Generate new price schedule
        self.electricity_price_schedule = self._generate_price_schedule()

        return self._get_observation()

    def render(self, mode: str = 'human') -> Optional[np.ndarray]:
        """
        Render the environment.

        Args:
            mode: Rendering mode

        Returns:
            RGB array if mode='rgb_array', None otherwise
        """
        state = self.battery.get_state()

        print(f"\n=== Battery Charging Environment ===")
        print(f"Step: {self.steps}/{self.max_episode_steps}")
        print(f"SOC: {state.soc:.3f} (Target: {self.target_soc:.3f})")
        print(f"SOH: {state.soh:.3f}")
        print(f"Voltage: {state.voltage:.3f} V")
        print(f"Current: {state.current:.3f} A")
        print(f"Temperature: {state.temperature-273.15:.1f} °C")
        print(f"Power: {state.power:.3f} W")
        print(f"Time of day: {self.time_of_day:.1f} h")
        print(f"Electricity price: {self._get_electricity_price():.3f}")
        print(f"Episode reward: {self.episode_reward:.2f}")
        print(f"Violations: {state.violations}")
        print("=" * 40)

        if mode == 'rgb_array':
            # Could implement visual rendering here
            return None

        return None

    def seed(self, seed: Optional[int] = None) -> List[int]:
        """Set random seed."""
        np.random.seed(seed)
        return [seed]

    def close(self):
        """Clean up environment resources."""
        pass
