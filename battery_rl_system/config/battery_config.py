"""
Battery configuration parameters for different chemistries.

This module defines all battery-specific parameters including:
- Electrochemical parameters (voltage, capacity, resistance)
- Thermal parameters (heat capacity, thermal conductivity)
- Degradation parameters (calendar aging, cycle aging, SEI growth)
- Safety limits (voltage, current, temperature)
"""

from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np


@dataclass
class ChemistryParams:
    """Parameters for a specific battery chemistry."""

    # Voltage parameters
    v_min: float  # Minimum safe voltage (V)
    v_max: float  # Maximum safe voltage (V)
    v_nominal: float  # Nominal voltage (V)

    # Resistance parameters (Thevenin equivalent circuit model)
    r0: float  # Ohmic resistance (Ohm)
    r1: float  # Polarization resistance 1 (Ohm)
    c1: float  # Polarization capacitance 1 (F)
    r2: float  # Polarization resistance 2 (Ohm)
    c2: float  # Polarization capacitance 2 (F)

    # Thermal parameters
    mass: float  # Cell mass (kg)
    cp: float  # Specific heat capacity (J/kg/K)
    h: float  # Heat transfer coefficient (W/m²/K)
    area: float  # Surface area for heat transfer (m²)

    # Current limits
    i_max_charge: float  # Maximum charging current (A)
    i_max_discharge: float  # Maximum discharging current (A)

    # Temperature limits
    temp_min: float  # Minimum safe temperature (K)
    temp_max: float  # Maximum safe temperature (K)
    temp_optimal: float  # Optimal operating temperature (K)

    # Degradation coefficients
    calendar_aging: float  # Calendar aging rate per day
    cycle_aging: float  # Cycle aging rate per Ah throughput
    sei_growth_rate: float  # SEI layer growth rate
    plating_rate: float  # Lithium plating rate
    temperature_sensitivity: float  # Temperature impact on aging

    # OCV curve parameters (for curve generation)
    ocv_coefficients: List[float] = field(default_factory=list)

    def get_ocv_curve(self, soc_points: np.ndarray) -> np.ndarray:
        """
        Generate Open Circuit Voltage curve for given SOC points.

        Args:
            soc_points: Array of SOC values [0, 1]

        Returns:
            OCV values corresponding to each SOC point
        """
        raise NotImplementedError("Subclass must implement get_ocv_curve")


@dataclass
class NMCParams(ChemistryParams):
    """
    Parameters for NMC (Nickel Manganese Cobalt) chemistry.

    NMC characteristics:
    - High energy density
    - Good power capability
    - Moderate cycle life
    - Temperature sensitive
    - Common in EVs and consumer electronics
    """

    v_min: float = 2.5
    v_max: float = 4.2
    v_nominal: float = 3.7

    r0: float = 0.05
    r1: float = 0.02
    c1: float = 1000.0
    r2: float = 0.03
    c2: float = 5000.0

    mass: float = 0.046
    cp: float = 800.0
    h: float = 5.0
    area: float = 0.005

    i_max_charge: float = 5.0
    i_max_discharge: float = 10.0

    temp_min: float = 273.15
    temp_max: float = 333.15
    temp_optimal: float = 298.15

    calendar_aging: float = 2e-5
    cycle_aging: float = 1e-4
    sei_growth_rate: float = 1e-6
    plating_rate: float = 1e-7
    temperature_sensitivity: float = 0.1

    def get_ocv_curve(self, soc_points: np.ndarray) -> np.ndarray:
        """
        NMC OCV curve - relatively smooth S-curve.

        Based on empirical data from literature:
        Chen et al. (2016) "Accurate electrical battery model..."
        """
        # Polynomial approximation of NMC OCV curve
        ocv = (2.5 + 1.7 * soc_points +
               0.3 * np.sin(np.pi * soc_points) -
               0.1 * soc_points**2 +
               0.2 * soc_points**3)

        return np.clip(ocv, self.v_min, self.v_max)


@dataclass
class LFPParams(ChemistryParams):
    """
    Parameters for LFP (Lithium Iron Phosphate) chemistry.

    LFP characteristics:
    - High safety (thermal stability)
    - Long cycle life
    - Lower energy density
    - Flat voltage plateau
    - Common in stationary storage and buses
    """

    v_min: float = 2.0
    v_max: float = 3.65
    v_nominal: float = 3.2

    r0: float = 0.03
    r1: float = 0.015
    c1: float = 1200.0
    r2: float = 0.025
    c2: float = 6000.0

    mass: float = 0.050
    cp: float = 900.0
    h: float = 4.5
    area: float = 0.0055

    i_max_charge: float = 4.0
    i_max_discharge: float = 8.0

    temp_min: float = 273.15
    temp_max: float = 333.15
    temp_optimal: float = 298.15

    calendar_aging: float = 1.5e-5
    cycle_aging: float = 8e-5
    sei_growth_rate: float = 8e-7
    plating_rate: float = 5e-8
    temperature_sensitivity: float = 0.08

    def get_ocv_curve(self, soc_points: np.ndarray) -> np.ndarray:
        """
        LFP OCV curve - characteristic flat plateau.

        LFP has a distinctive flat region due to two-phase reaction.
        """
        ocv = np.where(
            soc_points < 0.1,
            2.0 + 1.0 * soc_points / 0.1,
            np.where(
                soc_points < 0.9,
                3.2 + 0.1 * (soc_points - 0.1) / 0.8,
                3.3 + 0.35 * (soc_points - 0.9) / 0.1
            )
        )

        return ocv


@dataclass
class NCAParams(ChemistryParams):
    """
    Parameters for NCA (Nickel Cobalt Aluminum) chemistry.

    NCA characteristics:
    - Very high energy density
    - High power capability
    - Good cycle life
    - Requires careful thermal management
    - Used in Tesla vehicles
    """

    v_min: float = 2.7
    v_max: float = 4.3
    v_nominal: float = 3.6

    r0: float = 0.04
    r1: float = 0.018
    c1: float = 1100.0
    r2: float = 0.028
    c2: float = 5500.0

    mass: float = 0.048
    cp: float = 850.0
    h: float = 5.5
    area: float = 0.0052

    i_max_charge: float = 4.5
    i_max_discharge: float = 12.0

    temp_min: float = 273.15
    temp_max: float = 328.15
    temp_optimal: float = 293.15

    calendar_aging: float = 1.8e-5
    cycle_aging: float = 9e-5
    sei_growth_rate: float = 9e-7
    plating_rate: float = 8e-8
    temperature_sensitivity: float = 0.12

    def get_ocv_curve(self, soc_points: np.ndarray) -> np.ndarray:
        """
        NCA OCV curve - similar to NMC but slightly different coefficients.
        """
        ocv = (2.7 + 1.6 * soc_points +
               0.25 * np.sin(np.pi * soc_points) -
               0.08 * soc_points**2 +
               0.18 * soc_points**3)

        return np.clip(ocv, self.v_min, self.v_max)


@dataclass
class BatteryConfig:
    """
    Complete battery configuration including chemistry and operational parameters.
    """

    # Chemistry selection
    chemistry: str = 'NMC'  # Options: 'NMC', 'LFP', 'NCA'

    # Battery sizing
    nominal_capacity: float = 3.0  # Nominal capacity (Ah)
    num_cells_series: int = 1  # Number of cells in series
    num_cells_parallel: int = 1  # Number of cells in parallel

    # Initial conditions
    initial_soc: float = 0.5  # Initial state of charge [0, 1]
    initial_soh: float = 1.0  # Initial state of health [0, 1]
    initial_temperature: float = 298.15  # Initial temperature (K)

    # Simulation parameters
    dt: float = 1.0  # Simulation timestep (seconds)

    # Environmental conditions
    ambient_temperature: float = 298.15  # Ambient temperature (K)

    # Degradation tracking
    track_degradation: bool = True
    track_temperature: bool = True

    def get_chemistry_params(self) -> ChemistryParams:
        """Get chemistry-specific parameters."""
        chemistry_map = {
            'NMC': NMCParams(),
            'LFP': LFPParams(),
            'NCA': NCAParams(),
        }

        if self.chemistry not in chemistry_map:
            raise ValueError(f"Unknown chemistry: {self.chemistry}")

        return chemistry_map[self.chemistry]

    def get_total_capacity(self) -> float:
        """Calculate total pack capacity."""
        return self.nominal_capacity * self.num_cells_parallel

    def get_total_voltage(self, cell_voltage: float) -> float:
        """Calculate total pack voltage from cell voltage."""
        return cell_voltage * self.num_cells_series
