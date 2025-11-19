"""
Advanced thermal models for battery cells.

This module implements thermal modeling including:
- Lumped thermal model (0D)
- 3D thermal model (spatial temperature distribution)
- Cooling system modeling
"""

import numpy as np
from typing import Tuple, Optional
from scipy import sparse
from scipy.sparse.linalg import spsolve


class ThermalModel:
    """
    Lumped thermal model for battery cell.

    Treats the cell as a single thermal mass with uniform temperature.
    Uses Newton's law of cooling for heat dissipation.

    Energy balance:
    m * cp * dT/dt = Q_gen - Q_loss

    Where:
    - Q_gen: Heat generation (Joule + entropic + polarization)
    - Q_loss: Heat dissipation (convection + radiation)
    """

    def __init__(
        self,
        mass: float,
        specific_heat: float,
        surface_area: float,
        heat_transfer_coeff: float,
        ambient_temperature: float = 298.15
    ):
        """
        Initialize thermal model.

        Args:
            mass: Cell mass (kg)
            specific_heat: Specific heat capacity (J/kg/K)
            surface_area: Surface area for heat transfer (m²)
            heat_transfer_coeff: Heat transfer coefficient (W/m²/K)
            ambient_temperature: Ambient temperature (K)
        """
        self.mass = mass
        self.cp = specific_heat
        self.area = surface_area
        self.h = heat_transfer_coeff
        self.T_ambient = ambient_temperature

        self.thermal_mass = mass * specific_heat

    def compute_heat_generation(
        self,
        current: float,
        voltage: float,
        ocv: float,
        resistance: float
    ) -> float:
        """
        Compute heat generation rate.

        Components:
        1. Joule heating: I²R
        2. Polarization heating: I * (OCV - V_terminal)
        3. Entropic heating: I * T * dS/dT (approximated)

        Args:
            current: Current (A)
            voltage: Terminal voltage (V)
            ocv: Open circuit voltage (V)
            resistance: Total resistance (Ohm)

        Returns:
            Heat generation rate (W)
        """
        # Joule heating
        q_joule = current**2 * resistance

        # Polarization heating
        q_polarization = abs(current * (ocv - voltage))

        # Entropic heating (simplified approximation)
        q_entropic = abs(current) * 0.01

        total_heat = q_joule + q_polarization + q_entropic

        return total_heat

    def compute_heat_dissipation(self, temperature: float) -> float:
        """
        Compute heat dissipation rate.

        Uses Newton's law of cooling:
        Q_loss = h * A * (T - T_ambient)

        Args:
            temperature: Cell temperature (K)

        Returns:
            Heat dissipation rate (W)
        """
        q_convection = self.h * self.area * (temperature - self.T_ambient)

        # Radiation (small effect, often negligible)
        stefan_boltzmann = 5.67e-8  # W/m²/K⁴
        emissivity = 0.9
        q_radiation = (
            emissivity * stefan_boltzmann * self.area *
            (temperature**4 - self.T_ambient**4)
        )

        return q_convection + q_radiation

    def update_temperature(
        self,
        current_temperature: float,
        heat_generation: float,
        dt: float,
        cooling_power: float = 0.0
    ) -> float:
        """
        Update temperature for one timestep.

        Args:
            current_temperature: Current temperature (K)
            heat_generation: Heat generation rate (W)
            dt: Timestep (s)
            cooling_power: Active cooling power (W)

        Returns:
            New temperature (K)
        """
        heat_dissipation = self.compute_heat_dissipation(current_temperature)
        net_heat = heat_generation - heat_dissipation - cooling_power

        temp_delta = net_heat * dt / self.thermal_mass

        new_temperature = current_temperature + temp_delta

        return new_temperature


class ThermalModel3D:
    """
    3D thermal model for spatial temperature distribution.

    Solves the heat diffusion equation:
    ρ * cp * ∂T/∂t = k * ∇²T + Q_gen

    Using finite difference method on a 3D grid.

    This allows modeling:
    - Temperature gradients within cell
    - Hotspot formation
    - Cooling effectiveness
    """

    def __init__(
        self,
        dimensions: Tuple[float, float, float],
        grid_size: Tuple[int, int, int],
        thermal_conductivity: float,
        density: float,
        specific_heat: float,
        ambient_temperature: float = 298.15
    ):
        """
        Initialize 3D thermal model.

        Args:
            dimensions: Physical dimensions (L, W, H) in meters
            grid_size: Number of grid points (nx, ny, nz)
            thermal_conductivity: Thermal conductivity (W/m/K)
            density: Material density (kg/m³)
            specific_heat: Specific heat capacity (J/kg/K)
            ambient_temperature: Ambient temperature (K)
        """
        self.L, self.W, self.H = dimensions
        self.nx, self.ny, self.nz = grid_size

        self.k = thermal_conductivity
        self.rho = density
        self.cp = specific_heat
        self.T_ambient = ambient_temperature

        # Grid spacing
        self.dx = self.L / (self.nx - 1)
        self.dy = self.W / (self.ny - 1)
        self.dz = self.H / (self.nz - 1)

        # Initialize temperature field (uniform)
        self.T = np.ones((self.nx, self.ny, self.nz)) * ambient_temperature

        # Thermal diffusivity
        self.alpha = self.k / (self.rho * self.cp)

    def set_heat_generation(self, heat_generation_rate: float) -> np.ndarray:
        """
        Set volumetric heat generation rate.

        Args:
            heat_generation_rate: Total heat generation (W)

        Returns:
            3D array of volumetric heat generation (W/m³)
        """
        volume = self.L * self.W * self.H
        q_vol = heat_generation_rate / volume

        # Uniform distribution (can be modified for non-uniform)
        Q = np.ones((self.nx, self.ny, self.nz)) * q_vol

        return Q

    def apply_boundary_conditions(self, T: np.ndarray, heat_transfer_coeff: float) -> np.ndarray:
        """
        Apply convective boundary conditions.

        At boundaries: -k * ∂T/∂n = h * (T - T_ambient)

        Args:
            T: Temperature field
            heat_transfer_coeff: Heat transfer coefficient (W/m²/K)

        Returns:
            Temperature field with boundary conditions applied
        """
        # Simplified: Set boundary temperatures using convective BC
        # Front and back (x-direction)
        T[0, :, :] = self._convective_boundary(T[1, :, :], heat_transfer_coeff, self.dx)
        T[-1, :, :] = self._convective_boundary(T[-2, :, :], heat_transfer_coeff, self.dx)

        # Left and right (y-direction)
        T[:, 0, :] = self._convective_boundary(T[:, 1, :], heat_transfer_coeff, self.dy)
        T[:, -1, :] = self._convective_boundary(T[:, -2, :], heat_transfer_coeff, self.dy)

        # Top and bottom (z-direction)
        T[:, :, 0] = self._convective_boundary(T[:, :, 1], heat_transfer_coeff, self.dz)
        T[:, :, -1] = self._convective_boundary(T[:, :, -2], heat_transfer_coeff, self.dz)

        return T

    def _convective_boundary(self, T_interior: np.ndarray, h: float, dx: float) -> np.ndarray:
        """
        Calculate boundary temperature using convective BC.

        Args:
            T_interior: Temperature at interior point
            h: Heat transfer coefficient
            dx: Grid spacing

        Returns:
            Boundary temperature
        """
        # Simplified convective boundary condition
        biot = h * dx / self.k
        T_boundary = (T_interior + biot * self.T_ambient) / (1 + biot)

        return T_boundary

    def step(self, heat_generation: float, dt: float, heat_transfer_coeff: float = 10.0) -> np.ndarray:
        """
        Advance temperature field one timestep.

        Uses explicit finite difference method.

        Args:
            heat_generation: Total heat generation rate (W)
            dt: Timestep (s)
            heat_transfer_coeff: Heat transfer coefficient for boundaries

        Returns:
            Updated temperature field
        """
        # Volumetric heat generation
        Q = self.set_heat_generation(heat_generation)

        # Stability criterion (CFL condition)
        dt_max = 0.5 * min(self.dx**2, self.dy**2, self.dz**2) / (3 * self.alpha)
        if dt > dt_max:
            # Use multiple sub-steps
            n_substeps = int(np.ceil(dt / dt_max))
            dt_sub = dt / n_substeps
        else:
            n_substeps = 1
            dt_sub = dt

        # Time integration
        for _ in range(n_substeps):
            # Compute Laplacian using central differences
            T_new = self.T.copy()

            # Interior points
            for i in range(1, self.nx - 1):
                for j in range(1, self.ny - 1):
                    for k in range(1, self.nz - 1):
                        # Laplacian
                        d2T_dx2 = (self.T[i+1, j, k] - 2*self.T[i, j, k] + self.T[i-1, j, k]) / self.dx**2
                        d2T_dy2 = (self.T[i, j+1, k] - 2*self.T[i, j, k] + self.T[i, j-1, k]) / self.dy**2
                        d2T_dz2 = (self.T[i, j, k+1] - 2*self.T[i, j, k] + self.T[i, j, k-1]) / self.dz**2

                        laplacian = d2T_dx2 + d2T_dy2 + d2T_dz2

                        # Heat equation
                        dT_dt = self.alpha * laplacian + Q[i, j, k] / (self.rho * self.cp)

                        T_new[i, j, k] = self.T[i, j, k] + dT_dt * dt_sub

            # Apply boundary conditions
            T_new = self.apply_boundary_conditions(T_new, heat_transfer_coeff)

            self.T = T_new

        return self.T

    def get_average_temperature(self) -> float:
        """Get volume-averaged temperature."""
        return np.mean(self.T)

    def get_max_temperature(self) -> float:
        """Get maximum temperature (hotspot)."""
        return np.max(self.T)

    def get_temperature_gradient(self) -> float:
        """Get maximum temperature gradient magnitude."""
        grad_x = np.gradient(self.T, self.dx, axis=0)
        grad_y = np.gradient(self.T, self.dy, axis=1)
        grad_z = np.gradient(self.T, self.dz, axis=2)

        grad_magnitude = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)

        return np.max(grad_magnitude)

    def reset(self, temperature: float = None):
        """Reset temperature field."""
        if temperature is None:
            temperature = self.T_ambient

        self.T = np.ones((self.nx, self.ny, self.nz)) * temperature
