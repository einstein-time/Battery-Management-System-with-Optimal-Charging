"""
NASA Battery Dataset loader.

Dataset: NASA PCoE Lithium-ion Battery Aging Datasets
Contains cycling data with capacity fade over time.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
from torch.utils.data import Dataset


class NASABatteryDataset(Dataset):
    """
    NASA battery aging dataset.

    Features:
    - Voltage, current, temperature measurements
    - Capacity fade over cycles
    - Multiple battery cells with different aging profiles
    """

    def __init__(
        self,
        data_dir: str,
        sequence_length: int = 50,
        cells: Optional[List[str]] = None,
        normalize: bool = True,
        train: bool = True,
        train_split: float = 0.7
    ):
        """
        Initialize NASA dataset.

        Args:
            data_dir: Directory containing NASA data files
            sequence_length: Length of input sequences
            cells: List of cell IDs to load (e.g., ['B0005', 'B0006'])
            normalize: Whether to normalize features
            train: Load training or test data
            train_split: Fraction of data for training
        """
        self.data_dir = Path(data_dir)
        self.sequence_length = sequence_length
        self.normalize = normalize

        # Default cells if not specified
        if cells is None:
            cells = ['B0005', 'B0006', 'B0007', 'B0018']

        # Load data
        self.data = self._load_cells(cells)

        # Split train/test
        self._split_data(train, train_split)

        # Normalize if requested
        if normalize:
            self._normalize()

        # Create sequences
        self.sequences, self.targets = self._create_sequences()

    def _load_cells(self, cells: List[str]) -> Dict[str, pd.DataFrame]:
        """Load data for specified cells."""
        cell_data = {}

        for cell_id in cells:
            # Placeholder: In real implementation, load from actual NASA data files
            # For now, generate synthetic data with similar structure
            num_cycles = np.random.randint(100, 200)

            data = {
                'cycle': np.arange(num_cycles),
                'voltage': np.random.uniform(3.0, 4.2, num_cycles),
                'current': np.random.uniform(-2.0, 2.0, num_cycles),
                'temperature': np.random.uniform(20, 35, num_cycles),
                'capacity': 2.0 * np.exp(-0.01 * np.arange(num_cycles)) + np.random.normal(0, 0.01, num_cycles),
                'soc': np.random.uniform(0.2, 0.9, num_cycles),
                'soh': np.clip(1.0 - 0.005 * np.arange(num_cycles) + np.random.normal(0, 0.01, num_cycles), 0.5, 1.0),
            }

            cell_data[cell_id] = pd.DataFrame(data)

        return cell_data

    def _split_data(self, train: bool, train_split: float):
        """Split data into train/test."""
        split_data = {}

        for cell_id, df in self.data.items():
            split_idx = int(len(df) * train_split)

            if train:
                split_data[cell_id] = df.iloc[:split_idx]
            else:
                split_data[cell_id] = df.iloc[split_idx:]

        self.data = split_data

    def _normalize(self):
        """Normalize features to [0, 1] or [-1, 1]."""
        # Compute global statistics across all cells
        all_data = pd.concat(self.data.values(), ignore_index=True)

        self.stats = {
            'voltage_mean': all_data['voltage'].mean(),
            'voltage_std': all_data['voltage'].std(),
            'current_mean': all_data['current'].mean(),
            'current_std': all_data['current'].std(),
            'temperature_mean': all_data['temperature'].mean(),
            'temperature_std': all_data['temperature'].std(),
        }

        # Normalize each cell's data
        for cell_id in self.data:
            self.data[cell_id]['voltage'] = (
                (self.data[cell_id]['voltage'] - self.stats['voltage_mean']) /
                self.stats['voltage_std']
            )
            self.data[cell_id]['current'] = (
                (self.data[cell_id]['current'] - self.stats['current_mean']) /
                self.stats['current_std']
            )
            self.data[cell_id]['temperature'] = (
                (self.data[cell_id]['temperature'] - self.stats['temperature_mean']) /
                self.stats['temperature_std']
            )

    def _create_sequences(self) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for time-series prediction."""
        sequences = []
        targets = []

        for cell_id, df in self.data.items():
            # Features: voltage, current, temperature, soc
            features = df[['voltage', 'current', 'temperature', 'soc']].values

            # Target: SOH or capacity
            target_values = df['soh'].values

            # Create sliding windows
            for i in range(len(features) - self.sequence_length):
                seq = features[i:i + self.sequence_length]
                target = target_values[i + self.sequence_length]

                sequences.append(seq)
                targets.append(target)

        return np.array(sequences, dtype=np.float32), np.array(targets, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sequence = torch.FloatTensor(self.sequences[idx])
        target = torch.FloatTensor([self.targets[idx]])

        return sequence, target
