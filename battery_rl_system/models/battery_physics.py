"""
Battery physics simulation models.

This module implements comprehensive battery cell and pack models with:
- Electrochemical dynamics (voltage-current relationships)
- Equivalent circuit models (Thevenin model)
- State tracking (SOC, SOH, temperature)
- Multi-chemistry support (NMC, LFP, NCA)
- Safety monitoring

References:
- Plett, G. L. (2015). Battery Management Systems, Volume I: Battery Modeling
- Hu, X., et al. (2012). "A comparative study of equivalent circuit models..."
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import copy

from ..config.battery_config import BatteryConfig, ChemistryParams


@dataclass
class BatteryState:
    """Complete state of a battery cell at a given time."""

    # Core states
    soc: float  # State of Charge [0, 1]
    soh: float  # State of Health [0, 1]
    voltage: float  # Terminal voltage (V)
    current: float  # Current (A, positive=discharge, negative=charge)
    temperature: float  # Temperature (K)
    power: float  # Power (W)

    # Internal states (RC circuit model)
    v1: float = 0.0  # Voltage across RC pair 1
    v2: float = 0.0  # Voltage across RC pair 2

    # Degradation states
    capacity_fade: float = 0.0  # Capacity lost due to degradation
    resistance_growth: float = 0.0  # Resistance increase factor
    sei_thickness: float = 0.0  # SEI layer thickness (nm)
    lithium_plating: float = 0.0  # Lithium plating amount (Ah)

    # Tracking
    cycle_count: float = 0.0
    total_charge_throughput: float = 0.0  # Total Ah cycled

    # Safety
    violations: List[str] = None

    def __post_init__(self):
        if self.violations is None:
            self.violations = []


class BatteryCell:
    """
    Comprehensive battery cell model with physics-based simulation.

    This class simulates a single battery cell with:
    - Electrochemical dynamics (OCV, internal resistance)
    - Thermal dynamics (heat generation and dissipation)
    - Aging mechanisms (SEI growth, lithium plating, capacity fade)
    - Multi-chemistry support

    The model uses a second-order RC equivalent circuit:
    OCV --[R0]-- V1[R1,C1] -- V2[R2,C2] -- Terminal

    State equations:
    - SOC: dSOC/dt = -I / (3600 * Q)
    - Voltage: V = OCV(SOC) - I*R0 - V1 - V2
    - RC dynamics: dV1/dt = -V1/(R1*C1) + I/C1
    - Temperature: dT/dt = (Q_gen - Q_loss) / (m*cp)
    """

    def __init__(
        self,
        config: BatteryConfig,
        initial_soc: Optional[float] = None,
        initial_soh: Optional[float] = None,
        initial_temperature: Optional[float] = None
    ):
        """
        Initialize battery cell.

        Args:
            config: Battery configuration
            initial_soc: Initial state of charge [0, 1]
            initial_soh: Initial state of health [0, 1]
            initial_temperature: Initial temperature (K)
        """
        self.config = config
        self.params = config.get_chemistry_params()

        # Initialize state
        self.soc = initial_soc if initial_soc is not None else config.initial_soc
        self.soh = initial_soh if initial_soh is not None else config.initial_soh
        self.temperature = initial_temperature if initial_temperature is not None else config.initial_temperature

        # Current capacity (considering degradation)
        self.nominal_capacity = config.nominal_capacity
        self.current_capacity = self.nominal_capacity * self.soh

        # Internal states (RC circuit)
        self.v1 = 0.0  # Voltage across RC pair 1
        self.v2 = 0.0  # Voltage across RC pair 2

        # Compute initial voltage
        self.voltage = self._compute_voltage(self.soc, 0.0)
        self.current = 0.0
        self.power = 0.0

        # Degradation tracking
        self.cycle_count = 0.0
        self.total_charge_throughput = 0.0
        self.sei_thickness = 0.0
        self.lithium_plating = 0.0
        self.capacity_fade = 0.0
        self.resistance_growth = 0.0

        # History for analysis
        self.history: Dict[str, List[float]] = {
            'time': [],
            'soc': [],
            'soh': [],
            'voltage': [],
            'current': [],
            'temperature': [],
            'power': [],
            'v1': [],
            'v2': [],
        }

        # Time tracking
        self.time = 0.0

    def _compute_ocv(self, soc: float) -> float:
        """
        Compute Open Circuit Voltage for given SOC.

        Uses interpolation on chemistry-specific OCV curve.

        Args:
            soc: State of charge [0, 1]

        Returns:
            Open circuit voltage (V)
        """
        soc = np.clip(soc, 0.0, 1.0)

        # Generate OCV curve points
        soc_points = np.linspace(0, 1, 101)
        ocv_values = self.params.get_ocv_curve(soc_points)

        # Interpolate
        ocv = np.interp(soc, soc_points, ocv_values)

        return float(ocv)

    def _compute_voltage(self, soc: float, current: float, dt: float = 0.0) -> float:
        """
        Compute terminal voltage using equivalent circuit model.

        V_terminal = OCV(SOC) - I*R0 - V1 - V2

        Where:
        - OCV depends on SOC
        - R0, R1, R2 depend on temperature and SOH
        - V1, V2 are RC element voltages

        Args:
            soc: State of charge
            current: Applied current (A, positive=discharge)
            dt: Timestep for RC dynamics (s)

        Returns:
            Terminal voltage (V)
        """
        # Open circuit voltage
        ocv = self._compute_ocv(soc)

        # Temperature-dependent resistance scaling
        temp_factor = np.exp(1000 * (1/298.15 - 1/self.temperature))

        # SOH-dependent resistance scaling (resistance increases with aging)
        soh_factor = 1.0 + self.resistance_growth

        # Resistances
        r0 = self.params.r0 * temp_factor * soh_factor
        r1 = self.params.r1 * temp_factor * soh_factor
        r2 = self.params.r2 * temp_factor * soh_factor

        # Update RC element voltages if dt > 0
        if dt > 0:
            # RC dynamics: dV/dt = -V/(R*C) + I/C
            tau1 = r1 * self.params.c1
            tau2 = r2 * self.params.c2

            # Exponential integration
            self.v1 = self.v1 * np.exp(-dt/tau1) + current * r1 * (1 - np.exp(-dt/tau1))
            self.v2 = self.v2 * np.exp(-dt/tau2) + current * r2 * (1 - np.exp(-dt/tau2))

        # Terminal voltage
        voltage = ocv - current * r0 - self.v1 - self.v2

        # Enforce voltage limits
        voltage = np.clip(voltage, self.params.v_min, self.params.v_max)

        return float(voltage)

    def _update_thermal(self, current: float, dt: float) -> None:
        """
        Update battery temperature using thermal model.

        Heat generation:
        - Joule heating: I^2 * R_total
        - Entropic heating: I * T * (dOCV/dT)
        - Polarization heating: I * (V_RC)

        Heat dissipation:
        - Convection: h * A * (T - T_ambient)

        Equation:
        dT/dt = (Q_gen - Q_loss) / (m * cp)

        Args:
            current: Applied current (A)
            dt: Timestep (s)
        """
        # Total resistance for Joule heating
        temp_factor = np.exp(1000 * (1/298.15 - 1/self.temperature))
        soh_factor = 1.0 + self.resistance_growth

        r_total = (self.params.r0 + self.params.r1 + self.params.r2) * temp_factor * soh_factor

        # Heat generation
        joule_heating = current**2 * r_total  # Joule heating (W)
        polarization_heating = current * (self.v1 + self.v2)  # Polarization (W)

        # Entropic heating (simplified, typically small)
        entropic_heating = current * 0.01  # Approximate (W)

        total_heat_generation = joule_heating + abs(polarization_heating) + abs(entropic_heating)

        # Heat dissipation (Newton's law of cooling)
        ambient_temp = self.config.ambient_temperature
        heat_dissipation = (
            self.params.h *
            self.params.area *
            (self.temperature - ambient_temp)
        )

        # Net heat
        net_heat = total_heat_generation - heat_dissipation

        # Temperature change
        thermal_mass = self.params.mass * self.params.cp
        temp_delta = net_heat * dt / thermal_mass

        # Update temperature
        self.temperature += temp_delta

        # Enforce temperature limits
        self.temperature = np.clip(
            self.temperature,
            self.params.temp_min,
            self.params.temp_max
        )

    def _update_degradation(self, current: float, dt: float) -> None:
        """
        Update battery degradation (capacity fade and resistance growth).

        Degradation mechanisms:
        1. Calendar aging: Time-dependent degradation
        2. Cycle aging: Usage-dependent degradation
        3. SEI growth: Forms on anode, consumes lithium
        4. Lithium plating: Fast charging at low temperature

        Args:
            current: Applied current (A)
            dt: Timestep (s)
        """
        # 1. Calendar aging (time-based)
        calendar_factor = self.params.calendar_aging * dt / 86400  # Per day

        # Temperature acceleration (Arrhenius)
        temp_accel = np.exp((self.temperature - 298.15) / 10)
        calendar_factor *= temp_accel

        # 2. Cycle aging (charge throughput)
        charge_delta = abs(current) * dt / 3600  # Ah
        self.total_charge_throughput += charge_delta

        cycle_factor = self.params.cycle_aging * charge_delta

        # SOC stress (degradation higher at high SOC)
        if self.soc > 0.8:
            soc_stress = 1.5
        elif self.soc < 0.2:
            soc_stress = 1.2
        else:
            soc_stress = 1.0

        cycle_factor *= soc_stress

        # 3. SEI growth (accelerated at high temperature)
        sei_factor = self.params.sei_growth_rate * temp_accel * dt / 86400
        self.sei_thickness += sei_factor * 100  # Convert to nm

        # SEI contributes to capacity fade and resistance growth
        sei_degradation = sei_factor * 0.1

        # 4. Lithium plating (fast charging at low temperature)
        plating_degradation = 0.0
        if current < 0 and self.temperature < 288.15:  # Charging below 15°C
            # Plating risk increases with:
            # - Higher charging rate
            # - Lower temperature
            c_rate = abs(current) / self.current_capacity
            temp_delta = 288.15 - self.temperature

            plating_factor = c_rate * temp_delta / 10
            plating_amount = self.params.plating_rate * plating_factor * charge_delta

            self.lithium_plating += plating_amount
            plating_degradation = plating_amount * 0.2

        # Total degradation
        total_capacity_fade = (
            calendar_factor +
            cycle_factor +
            sei_degradation +
            plating_degradation
        )

        self.capacity_fade += total_capacity_fade

        # Resistance growth (typically smaller than capacity fade)
        self.resistance_growth += total_capacity_fade * 0.5

        # Update SOH (capacity-based)
        self.soh = max(0.5, 1.0 - self.capacity_fade)  # Minimum 50% SOH

        # Update current capacity
        self.current_capacity = self.nominal_capacity * self.soh

    def _check_safety_violations(self) -> List[str]:
        """
        Check for safety constraint violations.

        Returns:
            List of violated safety constraints
        """
        violations = []

        # Voltage limits
        if self.voltage < self.params.v_min:
            violations.append('undervoltage')
        if self.voltage > self.params.v_max:
            violations.append('overvoltage')

        # Current limits
        if self.current > self.params.i_max_discharge:
            violations.append('overcurrent_discharge')
        if self.current < -self.params.i_max_charge:
            violations.append('overcurrent_charge')

        # Temperature limits
        if self.temperature < self.params.temp_min:
            violations.append('undertemperature')
        if self.temperature > self.params.temp_max:
            violations.append('overtemperature')

        # SOC limits (safety margins)
        if self.soc < 0.05:
            violations.append('deep_discharge')
        if self.soc > 0.98:
            violations.append('overcharge')

        return violations

    def step(self, current: float, dt: Optional[float] = None) -> BatteryState:
        """
        Simulate battery for one timestep.

        Args:
            current: Applied current (A, positive=discharge, negative=charge)
            dt: Timestep (s), defaults to config.dt

        Returns:
            BatteryState object with all state variables
        """
        if dt is None:
            dt = self.config.dt

        # Store current
        self.current = float(current)

        # 1. Update SOC (Coulomb counting)
        # Q = ∫ I dt
        charge_delta = current * dt / 3600  # Convert to Ah
        soc_delta = charge_delta / self.current_capacity

        self.soc = np.clip(self.soc + soc_delta, 0.0, 1.0)

        # Track cycles (full cycle = 1 Ah throughput per Ah capacity)
        self.cycle_count += abs(charge_delta) / self.current_capacity

        # 2. Update voltage (including RC dynamics)
        self.voltage = self._compute_voltage(self.soc, current, dt)

        # 3. Update temperature
        if self.config.track_temperature:
            self._update_thermal(current, dt)

        # 4. Update degradation
        if self.config.track_degradation:
            self._update_degradation(current, dt)

        # 5. Compute power
        self.power = self.voltage * current

        # 6. Check safety
        violations = self._check_safety_violations()

        # 7. Update time
        self.time += dt

        # 8. Record history
        self.history['time'].append(self.time)
        self.history['soc'].append(self.soc)
        self.history['soh'].append(self.soh)
        self.history['voltage'].append(self.voltage)
        self.history['current'].append(self.current)
        self.history['temperature'].append(self.temperature)
        self.history['power'].append(self.power)
        self.history['v1'].append(self.v1)
        self.history['v2'].append(self.v2)

        # Return state
        return BatteryState(
            soc=self.soc,
            soh=self.soh,
            voltage=self.voltage,
            current=self.current,
            temperature=self.temperature,
            power=self.power,
            v1=self.v1,
            v2=self.v2,
            capacity_fade=self.capacity_fade,
            resistance_growth=self.resistance_growth,
            sei_thickness=self.sei_thickness,
            lithium_plating=self.lithium_plating,
            cycle_count=self.cycle_count,
            total_charge_throughput=self.total_charge_throughput,
            violations=violations
        )

    def reset(
        self,
        soc: Optional[float] = None,
        soh: Optional[float] = None,
        temperature: Optional[float] = None,
        reset_degradation: bool = False
    ) -> BatteryState:
        """
        Reset battery to specified state.

        Args:
            soc: State of charge [0, 1]
            soh: State of health [0, 1]
            temperature: Temperature (K)
            reset_degradation: If True, reset all degradation counters

        Returns:
            BatteryState after reset
        """
        if soc is not None:
            self.soc = np.clip(soc, 0.0, 1.0)

        if soh is not None:
            self.soh = np.clip(soh, 0.5, 1.0)
            self.current_capacity = self.nominal_capacity * self.soh

        if temperature is not None:
            self.temperature = temperature

        # Reset internal states
        self.v1 = 0.0
        self.v2 = 0.0
        self.current = 0.0
        self.voltage = self._compute_voltage(self.soc, 0.0)
        self.power = 0.0

        if reset_degradation:
            self.cycle_count = 0.0
            self.total_charge_throughput = 0.0
            self.sei_thickness = 0.0
            self.lithium_plating = 0.0
            self.capacity_fade = 0.0
            self.resistance_growth = 0.0
            self.soh = 1.0
            self.current_capacity = self.nominal_capacity

        # Clear history
        for key in self.history:
            self.history[key] = []

        # Reset time
        self.time = 0.0

        return self.get_state()

    def get_state(self) -> BatteryState:
        """Get current battery state."""
        return BatteryState(
            soc=self.soc,
            soh=self.soh,
            voltage=self.voltage,
            current=self.current,
            temperature=self.temperature,
            power=self.power,
            v1=self.v1,
            v2=self.v2,
            capacity_fade=self.capacity_fade,
            resistance_growth=self.resistance_growth,
            sei_thickness=self.sei_thickness,
            lithium_plating=self.lithium_plating,
            cycle_count=self.cycle_count,
            total_charge_throughput=self.total_charge_throughput,
            violations=self._check_safety_violations()
        )

    def get_history(self) -> Dict[str, np.ndarray]:
        """Get history as numpy arrays."""
        return {key: np.array(values) for key, values in self.history.items()}

    def clone(self) -> 'BatteryCell':
        """Create a deep copy of this battery cell."""
        return copy.deepcopy(self)


class BatteryPack:
    """
    Battery pack model with multiple cells in series/parallel configuration.

    Configuration:
    - Series connection: Voltages add, same current
    - Parallel connection: Currents add, same voltage

    The pack handles:
    - Cell balancing
    - Thermal management
    - Safety monitoring across all cells
    """

    def __init__(
        self,
        config: BatteryConfig,
        num_series: Optional[int] = None,
        num_parallel: Optional[int] = None
    ):
        """
        Initialize battery pack.

        Args:
            config: Battery configuration for individual cells
            num_series: Number of cells in series
            num_parallel: Number of cells in parallel
        """
        self.config = config

        self.num_series = num_series if num_series is not None else config.num_cells_series
        self.num_parallel = num_parallel if num_parallel is not None else config.num_cells_parallel

        # Create cells
        self.cells: List[List[BatteryCell]] = []
        for i in range(self.num_series):
            series_group = []
            for j in range(self.num_parallel):
                cell = BatteryCell(config)
                series_group.append(cell)
            self.cells.append(series_group)

        self.total_capacity = config.get_total_capacity()

    def step(self, pack_current: float, dt: Optional[float] = None) -> Dict:
        """
        Simulate pack for one timestep.

        Args:
            pack_current: Total pack current (A)
            dt: Timestep (s)

        Returns:
            Pack-level state dictionary
        """
        # Current distribution in parallel (assuming balanced)
        cell_current = pack_current / self.num_parallel

        # Simulate each cell
        all_states = []
        for series_group in self.cells:
            for cell in series_group:
                state = cell.step(cell_current, dt)
                all_states.append(state)

        # Aggregate pack-level metrics
        pack_voltage = sum(cell.voltage for cell in self.cells[0]) * self.num_series
        pack_soc = np.mean([state.soc for state in all_states])
        pack_soh = np.mean([state.soh for state in all_states])
        pack_temp = np.mean([state.temperature for state in all_states])
        pack_power = pack_voltage * pack_current

        # Collect all violations
        all_violations = []
        for state in all_states:
            all_violations.extend(state.violations)

        return {
            'voltage': pack_voltage,
            'current': pack_current,
            'soc': pack_soc,
            'soh': pack_soh,
            'temperature': pack_temp,
            'power': pack_power,
            'violations': list(set(all_violations)),
            'cell_states': all_states,
        }

    def reset(self, **kwargs) -> Dict:
        """Reset all cells in the pack."""
        for series_group in self.cells:
            for cell in series_group:
                cell.reset(**kwargs)

        return self.get_state()

    def get_state(self) -> Dict:
        """Get current pack state."""
        all_states = []
        for series_group in self.cells:
            for cell in series_group:
                all_states.append(cell.get_state())

        pack_voltage = sum(self.cells[0][0].voltage for _ in range(self.num_series))
        pack_soc = np.mean([state.soc for state in all_states])
        pack_soh = np.mean([state.soh for state in all_states])
        pack_temp = np.mean([state.temperature for state in all_states])

        return {
            'voltage': pack_voltage,
            'current': self.cells[0][0].current,
            'soc': pack_soc,
            'soh': pack_soh,
            'temperature': pack_temp,
            'cell_states': all_states,
        }
