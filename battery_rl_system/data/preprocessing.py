"""Data preprocessing utilities for battery datasets."""

import numpy as np
import pandas as pd
from typing import Tuple, List
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class BatteryDataProcessor:
    """Preprocessing for battery time-series data."""

    def __init__(self, normalization: str = 'standard'):
        """
        Initialize processor.

        Args:
            normalization: 'standard' or 'minmax'
        """
        self.normalization = normalization
        self.scalers = {}

    def fit_transform(self, data: pd.DataFrame, features: List[str]) -> np.ndarray:
        """Fit scalers and transform data."""
        transformed = data.copy()

        for feature in features:
            if self.normalization == 'standard':
                scaler = StandardScaler()
            else:
                scaler = MinMaxScaler()

            transformed[feature] = scaler.fit_transform(data[[feature]])
            self.scalers[feature] = scaler

        return transformed[features].values

    def transform(self, data: pd.DataFrame, features: List[str]) -> np.ndarray:
        """Transform data using fitted scalers."""
        transformed = data.copy()

        for feature in features:
            if feature in self.scalers:
                transformed[feature] = self.scalers[feature].transform(data[[feature]])

        return transformed[features].values

    def inverse_transform(self, data: np.ndarray, feature: str) -> np.ndarray:
        """Inverse transform for a feature."""
        if feature in self.scalers:
            return self.scalers[feature].inverse_transform(data)
        return data


def create_sequences(data: np.ndarray, targets: np.ndarray, sequence_length: int,
                    stride: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding window sequences.

    Args:
        data: Input data [time, features]
        targets: Target values [time]
        sequence_length: Length of sequences
        stride: Step size between sequences

    Returns:
        sequences [num_sequences, sequence_length, features], targets [num_sequences]
    """
    sequences, seq_targets = [], []

    for i in range(0, len(data) - sequence_length, stride):
        sequences.append(data[i:i + sequence_length])
        seq_targets.append(targets[i + sequence_length])

    return np.array(sequences), np.array(seq_targets)


def add_noise(data: np.ndarray, noise_level: float = 0.01) -> np.ndarray:
    """Add Gaussian noise for data augmentation."""
    noise = np.random.normal(0, noise_level, data.shape)
    return data + noise


def time_warp(data: np.ndarray, sigma: float = 0.2, knot: int = 4) -> np.ndarray:
    """Time warping augmentation for time-series."""
    from scipy.interpolate import CubicSpline

    orig_steps = np.arange(data.shape[0])
    random_warps = np.random.normal(loc=1.0, scale=sigma, size=(knot+2,))
    warp_steps = (np.ones((data.shape[0], 1)) * (np.linspace(0, data.shape[0]-1., num=knot+2))).T
    time_warp = CubicSpline(warp_steps[:, 0], warp_steps * random_warps)(orig_steps)
    scale = (data.shape[0]-1) / time_warp[-1]
    warped = np.interp(orig_steps, time_warp*scale, data, axis=0)
    return warped
