"""
Battery degradation models.

This module implements detailed degradation mechanisms:
- SEI (Solid Electrolyte Interface) growth
- Lithium plating
- Active material loss
- Structural degradation
"""

import numpy as np
from typing import Dict, Tuple
from dataclasses import dataclass


@dataclass
class DegradationState:
    """State of battery degradation."""

    capacity_fade: float  # Fractional capacity loss [0, 1]
    resistance_increase: float  # Fractional resistance increase [0, inf]
    sei_thickness: float  # SEI layer thickness (nm)
    lithium_plating: float  # Amount of plated lithium (Ah)
    active_material_loss: float  # Fractional active material loss
    structural_degradation: float  # Fractional structural damage


class DegradationModel:
    """
    Comprehensive degradation model for lithium-ion batteries.

    Tracks multiple degradation mechanisms and their interactions.

    References:
    - Pinson, M. B., & Bazant, M. Z. (2013). "Theory of SEI formation in rechargeable batteries"
    - Yang, X. G., et al. (2017). "Modeling of lithium plating induced aging..."
    """

    def __init__(
        self,
        chemistry: str = 'NMC',
        initial_capacity: float = 3.0,
        temperature: float = 298.15
    ):
        """
        Initialize degradation model.

        Args:
            chemistry: Battery chemistry type
            initial_capacity: Initial capacity (Ah)
            temperature: Operating temperature (K)
        """
        self.chemistry = chemistry
        self.initial_capacity = initial_capacity
        self.temperature = temperature

        # Degradation state
        self.capacity_fade = 0.0
        self.resistance_increase = 0.0
        self.sei_thickness = 0.0  # nm
        self.lithium_plating = 0.0  # Ah
        self.active_material_loss = 0.0
        self.structural_degradation = 0.0

        # Tracking
        self.time_elapsed = 0.0  # seconds
        self.total_charge_throughput = 0.0  # Ah
        self.equivalent_cycles = 0.0

        # Load degradation parameters
        self.params = self._load_degradation_params(chemistry)

    def _load_degradation_params(self, chemistry: str) -> Dict:
        """Load chemistry-specific degradation parameters."""

        if chemistry == 'NMC':
            return {
                # SEI growth
                'sei_k0': 1e-8,  # SEI growth rate constant (m/s)
                'sei_Ea': 40000,  # Activation energy (J/mol)
                'sei_resistance': 5e6,  # SEI specific resistance (Ohm*m²)

                # Lithium plating
                'plating_threshold_current': 1.5,  # C-rate threshold
                'plating_threshold_temp': 288.15,  # K
                'plating_reversibility': 0.3,  # Fraction that can be stripped

                # Cycle aging
                'cycle_k': 1e-4,  # Base cycle aging rate
                'cycle_temp_coeff': 0.1,  # Temperature sensitivity
                'cycle_soc_stress': {0.9: 1.5, 0.8: 1.2, 0.5: 1.0, 0.2: 1.1},

                # Calendar aging
                'calendar_k': 2e-5,  # Base calendar aging (per day)
                'calendar_temp_coeff': 0.12,
                'calendar_soc_stress': {0.9: 1.8, 0.7: 1.3, 0.5: 1.0, 0.3: 0.9},

                # Active material loss
                'am_loss_rate': 5e-6,  # Per cycle

                # Structural degradation
                'structural_k': 1e-6,  # Base rate
            }

        elif chemistry == 'LFP':
            return {
                'sei_k0': 8e-9,
                'sei_Ea': 35000,
                'sei_resistance': 4e6,

                'plating_threshold_current': 1.2,
                'plating_threshold_temp': 283.15,
                'plating_reversibility': 0.4,

                'cycle_k': 8e-5,
                'cycle_temp_coeff': 0.08,
                'cycle_soc_stress': {0.95: 1.3, 0.85: 1.1, 0.5: 1.0, 0.15: 1.05},

                'calendar_k': 1.5e-5,
                'calendar_temp_coeff': 0.09,
                'calendar_soc_stress': {0.95: 1.5, 0.75: 1.2, 0.5: 1.0, 0.25: 0.95},

                'am_loss_rate': 3e-6,
                'structural_k': 8e-7,
            }

        else:  # NCA or default
            return {
                'sei_k0': 1.2e-8,
                'sei_Ea': 42000,
                'sei_resistance': 5.5e6,

                'plating_threshold_current': 1.6,
                'plating_threshold_temp': 290.15,
                'plating_reversibility': 0.25,

                'cycle_k': 9e-5,
                'cycle_temp_coeff': 0.11,
                'cycle_soc_stress': {0.9: 1.6, 0.8: 1.25, 0.5: 1.0, 0.2: 1.15},

                'calendar_k': 1.8e-5,
                'calendar_temp_coeff': 0.11,
                'calendar_soc_stress': {0.9: 1.7, 0.7: 1.25, 0.5: 1.0, 0.3: 0.92},

                'am_loss_rate': 4e-6,
                'structural_k': 9e-7,
            }

    def update(
        self,
        current: float,
        soc: float,
        temperature: float,
        dt: float
    ) -> DegradationState:
        """
        Update all degradation mechanisms.

        Args:
            current: Applied current (A, positive=discharge)
            soc: State of charge [0, 1]
            temperature: Temperature (K)
            dt: Timestep (s)

        Returns:
            Updated degradation state
        """
        self.temperature = temperature

        # Update each mechanism
        self._update_sei_growth(dt)
        self._update_lithium_plating(current, soc, temperature, dt)
        self._update_cycle_aging(current, soc, temperature, dt)
        self._update_calendar_aging(soc, temperature, dt)
        self._update_active_material_loss(dt)
        self._update_structural_degradation(current, dt)

        # Update tracking
        self.time_elapsed += dt
        charge_delta = abs(current) * dt / 3600
        self.total_charge_throughput += charge_delta
        self.equivalent_cycles = self.total_charge_throughput / self.initial_capacity

        return self.get_state()

    def _update_sei_growth(self, dt: float):
        """
        Update SEI layer thickness.

        SEI growth follows a parabolic law (diffusion-limited):
        dδ/dt = k * exp(-Ea/RT) / √δ

        Where δ is SEI thickness.
        """
        R = 8.314  # Gas constant (J/mol/K)

        # Temperature-dependent rate constant
        k = self.params['sei_k0'] * np.exp(
            -self.params['sei_Ea'] / (R * self.temperature)
        )

        # Parabolic growth
        if self.sei_thickness < 1e-9:  # Avoid division by zero
            self.sei_thickness = 1e-9

        growth_rate = k / np.sqrt(self.sei_thickness * 1e-9)  # Convert nm to m
        delta_thickness = growth_rate * dt * 1e9  # Convert back to nm

        self.sei_thickness += delta_thickness

        # SEI contributes to capacity fade and resistance increase
        sei_capacity_loss = delta_thickness * 1e-4
        sei_resistance_increase = delta_thickness * 1e-3

        self.capacity_fade += sei_capacity_loss
        self.resistance_increase += sei_resistance_increase

    def _update_lithium_plating(
        self,
        current: float,
        soc: float,
        temperature: float,
        dt: float
    ):
        """
        Update lithium plating.

        Plating occurs during fast charging at low temperatures.
        Some plating is reversible (can be stripped), some is permanent.
        """
        # Only during charging
        if current >= 0:
            return

        c_rate = abs(current) / self.initial_capacity

        # Check plating conditions
        temp_threshold = self.params['plating_threshold_temp']
        current_threshold = self.params['plating_threshold_current']

        if temperature < temp_threshold and c_rate > current_threshold:
            # Plating severity increases with:
            # - Lower temperature
            # - Higher C-rate
            temp_factor = (temp_threshold - temperature) / 10
            current_factor = (c_rate - current_threshold)

            plating_rate = temp_factor * current_factor * 1e-5

            charge_delta = abs(current) * dt / 3600
            plating_amount = plating_rate * charge_delta

            self.lithium_plating += plating_amount

            # Permanent capacity loss (irreversible plating)
            reversibility = self.params['plating_reversibility']
            permanent_loss = plating_amount * (1 - reversibility)

            self.capacity_fade += permanent_loss / self.initial_capacity
            self.resistance_increase += permanent_loss * 0.1

    def _update_cycle_aging(
        self,
        current: float,
        soc: float,
        temperature: float,
        dt: float
    ):
        """
        Update cycle aging (usage-dependent degradation).

        Cycle aging depends on:
        - Charge throughput
        - Temperature
        - SOC stress
        - C-rate
        """
        charge_delta = abs(current) * dt / 3600

        if charge_delta < 1e-6:
            return

        # Base rate
        base_rate = self.params['cycle_k']

        # Temperature acceleration (Arrhenius-like)
        temp_factor = np.exp(
            self.params['cycle_temp_coeff'] * (temperature - 298.15) / 10
        )

        # SOC stress
        soc_stress_map = self.params['cycle_soc_stress']
        soc_keys = sorted(soc_stress_map.keys())

        # Find appropriate stress factor
        soc_stress = 1.0
        for soc_threshold in reversed(soc_keys):
            if soc >= soc_threshold:
                soc_stress = soc_stress_map[soc_threshold]
                break

        # C-rate stress (higher rates cause more damage)
        c_rate = abs(current) / self.initial_capacity
        c_rate_stress = 1.0 + 0.5 * max(0, c_rate - 1.0)

        # Total cycle aging
        cycle_aging = base_rate * temp_factor * soc_stress * c_rate_stress * charge_delta

        self.capacity_fade += cycle_aging
        self.resistance_increase += cycle_aging * 0.6

    def _update_calendar_aging(self, soc: float, temperature: float, dt: float):
        """
        Update calendar aging (time-dependent degradation).

        Calendar aging depends on:
        - Time elapsed
        - Temperature
        - SOC (storage state)
        """
        # Base rate (per day)
        base_rate = self.params['calendar_k']

        # Temperature acceleration
        temp_factor = np.exp(
            self.params['calendar_temp_coeff'] * (temperature - 298.15) / 10
        )

        # SOC stress (higher SOC during storage = more aging)
        soc_stress_map = self.params['calendar_soc_stress']
        soc_keys = sorted(soc_stress_map.keys())

        soc_stress = 1.0
        for soc_threshold in reversed(soc_keys):
            if soc >= soc_threshold:
                soc_stress = soc_stress_map[soc_threshold]
                break

        # Calendar aging
        dt_days = dt / 86400
        calendar_aging = base_rate * temp_factor * soc_stress * dt_days

        self.capacity_fade += calendar_aging
        self.resistance_increase += calendar_aging * 0.4

    def _update_active_material_loss(self, dt: float):
        """
        Update active material loss.

        Active material can be lost due to:
        - Particle cracking
        - Loss of electrical contact
        - Dissolution
        """
        # Proportional to equivalent cycles
        am_loss_rate = self.params['am_loss_rate']

        # Accelerated by existing degradation
        acceleration = 1.0 + self.structural_degradation

        am_loss = am_loss_rate * acceleration * (dt / 86400)

        self.active_material_loss += am_loss
        self.capacity_fade += am_loss * 0.5

    def _update_structural_degradation(self, current: float, dt: float):
        """
        Update structural degradation.

        Structural damage from:
        - Volume changes during cycling
        - Mechanical stress
        """
        # Base rate
        base_rate = self.params['structural_k']

        # Accelerated by high currents (mechanical stress)
        c_rate = abs(current) / self.initial_capacity
        stress_factor = 1.0 + c_rate**2

        structural_deg = base_rate * stress_factor * (dt / 86400)

        self.structural_degradation += structural_deg
        self.capacity_fade += structural_deg * 0.3
        self.resistance_increase += structural_deg * 0.5

    def get_state(self) -> DegradationState:
        """Get current degradation state."""
        return DegradationState(
            capacity_fade=self.capacity_fade,
            resistance_increase=self.resistance_increase,
            sei_thickness=self.sei_thickness,
            lithium_plating=self.lithium_plating,
            active_material_loss=self.active_material_loss,
            structural_degradation=self.structural_degradation
        )

    def get_soh(self) -> float:
        """Calculate state of health based on capacity fade."""
        return max(0.5, 1.0 - self.capacity_fade)

    def reset(self):
        """Reset degradation to initial state."""
        self.capacity_fade = 0.0
        self.resistance_increase = 0.0
        self.sei_thickness = 0.0
        self.lithium_plating = 0.0
        self.active_material_loss = 0.0
        self.structural_degradation = 0.0
        self.time_elapsed = 0.0
        self.total_charge_throughput = 0.0
        self.equivalent_cycles = 0.0


class SEIGrowthModel:
    """
    Detailed SEI (Solid Electrolyte Interface) growth model.

    SEI layer forms on anode surface and grows over time.
    It consumes lithium ions, reducing capacity.
    """

    def __init__(self, k0: float = 1e-8, Ea: float = 40000):
        """
        Initialize SEI growth model.

        Args:
            k0: Pre-exponential factor (m/s)
            Ea: Activation energy (J/mol)
        """
        self.k0 = k0
        self.Ea = Ea
        self.thickness = 0.0  # nm

    def grow(self, temperature: float, dt: float) -> float:
        """
        Calculate SEI growth for timestep.

        Uses parabolic law: dδ/dt = k(T) / √δ

        Args:
            temperature: Temperature (K)
            dt: Timestep (s)

        Returns:
            SEI thickness change (nm)
        """
        R = 8.314  # J/mol/K

        # Arrhenius rate constant
        k = self.k0 * np.exp(-self.Ea / (R * temperature))

        # Parabolic growth
        if self.thickness < 1e-9:
            self.thickness = 1e-9

        growth_rate = k / np.sqrt(self.thickness * 1e-9)
        delta_thickness = growth_rate * dt * 1e9  # Convert to nm

        self.thickness += delta_thickness

        return delta_thickness


class LithiumPlatingModel:
    """
    Lithium plating model for fast charging at low temperatures.

    Plating occurs when lithium ions are reduced on anode surface
    instead of intercalating. This is irreversible damage.
    """

    def __init__(self, temp_threshold: float = 288.15, current_threshold: float = 1.5):
        """
        Initialize lithium plating model.

        Args:
            temp_threshold: Temperature below which plating can occur (K)
            current_threshold: C-rate above which plating can occur
        """
        self.temp_threshold = temp_threshold
        self.current_threshold = current_threshold
        self.total_plating = 0.0  # Ah

    def check_plating(
        self,
        current: float,
        temperature: float,
        capacity: float,
        dt: float
    ) -> float:
        """
        Check for lithium plating and compute amount.

        Args:
            current: Charging current (A, negative for charging)
            temperature: Temperature (K)
            capacity: Cell capacity (Ah)
            dt: Timestep (s)

        Returns:
            Amount of plated lithium (Ah)
        """
        # Only during charging
        if current >= 0:
            return 0.0

        c_rate = abs(current) / capacity

        # Check conditions
        if temperature >= self.temp_threshold or c_rate <= self.current_threshold:
            return 0.0

        # Plating severity
        temp_factor = (self.temp_threshold - temperature) / 10
        current_factor = (c_rate - self.current_threshold)

        plating_fraction = temp_factor * current_factor * 1e-3

        # Amount plated
        charge_delta = abs(current) * dt / 3600
        plating_amount = plating_fraction * charge_delta

        self.total_plating += plating_amount

        return plating_amount
