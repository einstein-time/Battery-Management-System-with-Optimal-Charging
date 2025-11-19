"""
Kalman filtering for battery state estimation.

Implements Extended Kalman Filter (EKF) and Unscented Kalman Filter (UKF)
for fusing multiple sensor measurements and model predictions.
"""

import numpy as np
from typing import Callable, Tuple, Optional
from scipy.linalg import cho_factor, cho_solve


class ExtendedKalmanFilter:
    """
    Extended Kalman Filter for nonlinear battery state estimation.

    Estimates SOC by fusing:
    - Coulomb counting
    - Voltage measurements
    - ML model predictions
    """

    def __init__(
        self,
        state_dim: int = 2,  # [SOC, capacity]
        measurement_dim: int = 2,  # [voltage, ML_SOC]
        process_noise: float = 1e-5,
        measurement_noise: float = 1e-3
    ):
        """
        Initialize EKF.

        Args:
            state_dim: Dimension of state vector
            measurement_dim: Dimension of measurement vector
            process_noise: Process noise covariance
            measurement_noise: Measurement noise covariance
        """
        self.state_dim = state_dim
        self.measurement_dim = measurement_dim

        # State estimate
        self.x = np.zeros(state_dim)  # [SOC, capacity]

        # Covariance matrix
        self.P = np.eye(state_dim) * 0.1

        # Process noise covariance
        self.Q = np.eye(state_dim) * process_noise

        # Measurement noise covariance
        self.R = np.eye(measurement_dim) * measurement_noise

    def predict(
        self,
        current: float,
        dt: float,
        capacity: float
    ):
        """
        Prediction step (time update).

        Args:
            current: Applied current (A)
            dt: Time step (s)
            capacity: Battery capacity (Ah)
        """
        # State transition (Coulomb counting)
        soc_delta = -current * dt / (3600 * capacity)

        # Predicted state
        self.x[0] = np.clip(self.x[0] + soc_delta, 0, 1)
        # Capacity assumed constant in prediction (updated in measurement)

        # Jacobian of state transition
        F = np.array([
            [1.0, -current * dt / (3600 * capacity**2)],
            [0.0, 1.0]
        ])

        # Predicted covariance
        self.P = F @ self.P @ F.T + self.Q

    def update(
        self,
        voltage: float,
        ml_soc: float,
        ocv_func: Callable[[float], float],
        resistance: float
    ):
        """
        Update step (measurement update).

        Args:
            voltage: Measured terminal voltage (V)
            ml_soc: SOC estimate from ML model
            ocv_func: Function to compute OCV from SOC
            resistance: Internal resistance (Ohm)
        """
        # Predicted measurements
        predicted_ocv = ocv_func(self.x[0])
        predicted_voltage = predicted_ocv  # Simplified (no current in measurement)

        # Measurement vector
        z = np.array([voltage, ml_soc])
        h = np.array([predicted_voltage, self.x[0]])

        # Measurement Jacobian
        # ∂voltage/∂SOC ≈ dOCV/dSOC
        docv_dsoc = (ocv_func(self.x[0] + 0.01) - ocv_func(self.x[0])) / 0.01

        H = np.array([
            [docv_dsoc, 0.0],
            [1.0, 0.0]
        ])

        # Innovation
        y = z - h

        # Innovation covariance
        S = H @ self.P @ H.T + self.R

        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)

        # Updated state
        self.x = self.x + K @ y
        self.x[0] = np.clip(self.x[0], 0, 1)

        # Updated covariance
        I = np.eye(self.state_dim)
        self.P = (I - K @ H) @ self.P

    def get_soc(self) -> float:
        """Get current SOC estimate."""
        return float(self.x[0])

    def get_capacity(self) -> float:
        """Get current capacity estimate."""
        return float(self.x[1])

    def get_uncertainty(self) -> float:
        """Get SOC uncertainty (standard deviation)."""
        return float(np.sqrt(self.P[0, 0]))

    def reset(self, initial_soc: float = 0.5, initial_capacity: float = 3.0):
        """Reset filter."""
        self.x = np.array([initial_soc, initial_capacity])
        self.P = np.eye(self.state_dim) * 0.1


class UnscentedKalmanFilter:
    """
    Unscented Kalman Filter for battery state estimation.

    Better handles nonlinearities than EKF.
    """

    def __init__(
        self,
        state_dim: int = 2,
        measurement_dim: int = 2,
        process_noise: float = 1e-5,
        measurement_noise: float = 1e-3,
        alpha: float = 1e-3,
        beta: float = 2.0,
        kappa: float = 0.0
    ):
        """Initialize UKF."""
        self.state_dim = state_dim
        self.measurement_dim = measurement_dim

        # State and covariance
        self.x = np.zeros(state_dim)
        self.P = np.eye(state_dim) * 0.1

        # Noise covariances
        self.Q = np.eye(state_dim) * process_noise
        self.R = np.eye(measurement_dim) * measurement_noise

        # Sigma point parameters
        self.alpha = alpha
        self.beta = beta
        self.kappa = kappa
        self.lambda_ = alpha**2 * (state_dim + kappa) - state_dim

        # Weights
        self.weights_m, self.weights_c = self._compute_weights()

    def _compute_weights(self):
        """Compute sigma point weights."""
        n = self.state_dim
        lambda_ = self.lambda_

        # Mean weights
        weights_m = np.zeros(2 * n + 1)
        weights_m[0] = lambda_ / (n + lambda_)
        weights_m[1:] = 1 / (2 * (n + lambda_))

        # Covariance weights
        weights_c = weights_m.copy()
        weights_c[0] += (1 - self.alpha**2 + self.beta)

        return weights_m, weights_c

    def _generate_sigma_points(self):
        """Generate sigma points."""
        n = self.state_dim
        lambda_ = self.lambda_

        # Cholesky decomposition
        L = np.linalg.cholesky((n + lambda_) * self.P)

        # Sigma points
        sigma_points = np.zeros((2 * n + 1, n))
        sigma_points[0] = self.x

        for i in range(n):
            sigma_points[i + 1] = self.x + L[:, i]
            sigma_points[n + i + 1] = self.x - L[:, i]

        return sigma_points

    def predict(
        self,
        transition_func: Callable[[np.ndarray, float], np.ndarray],
        dt: float
    ):
        """
        Prediction step.

        Args:
            transition_func: State transition function f(x, dt)
            dt: Time step
        """
        # Generate sigma points
        sigma_points = self._generate_sigma_points()

        # Propagate sigma points
        predicted_sigma = np.array([transition_func(sp, dt) for sp in sigma_points])

        # Predicted mean
        self.x = np.sum(self.weights_m[:, None] * predicted_sigma, axis=0)

        # Predicted covariance
        diff = predicted_sigma - self.x
        self.P = np.sum(self.weights_c[:, None, None] * (diff[:, :, None] @ diff[:, None, :]), axis=0) + self.Q

    def update(
        self,
        measurement: np.ndarray,
        measurement_func: Callable[[np.ndarray], np.ndarray]
    ):
        """
        Update step.

        Args:
            measurement: Measurement vector z
            measurement_func: Measurement function h(x)
        """
        # Generate sigma points
        sigma_points = self._generate_sigma_points()

        # Propagate through measurement function
        predicted_measurements = np.array([measurement_func(sp) for sp in sigma_points])

        # Predicted measurement mean
        z_pred = np.sum(self.weights_m[:, None] * predicted_measurements, axis=0)

        # Innovation covariance
        diff_z = predicted_measurements - z_pred
        P_zz = np.sum(self.weights_c[:, None, None] * (diff_z[:, :, None] @ diff_z[:, None, :]), axis=0) + self.R

        # Cross-covariance
        diff_x = sigma_points - self.x
        P_xz = np.sum(self.weights_c[:, None, None] * (diff_x[:, :, None] @ diff_z[:, None, :]), axis=0)

        # Kalman gain
        K = P_xz @ np.linalg.inv(P_zz)

        # Update
        self.x = self.x + K @ (measurement - z_pred)
        self.P = self.P - K @ P_zz @ K.T

    def get_state(self) -> np.ndarray:
        """Get current state estimate."""
        return self.x.copy()

    def get_covariance(self) -> np.ndarray:
        """Get state covariance."""
        return self.P.copy()
