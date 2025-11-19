"""
Battery physics models module.

This module contains comprehensive battery simulation models including:
- Electrochemical dynamics
- Thermal dynamics
- Degradation mechanisms
- Multi-chemistry support
"""

from .battery_physics import BatteryCell, BatteryPack
from .thermal_model import ThermalModel, ThermalModel3D
from .degradation_model import DegradationModel, SEIGrowthModel, LithiumPlatingModel

__all__ = [
    'BatteryCell',
    'BatteryPack',
    'ThermalModel',
    'ThermalModel3D',
    'DegradationModel',
    'SEIGrowthModel',
    'LithiumPlatingModel',
]
