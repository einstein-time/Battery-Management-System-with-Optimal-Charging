"""
CALCE Battery Dataset loader.

Center for Advanced Life Cycle Engineering battery data.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional, Tuple
import torch
from torch.utils.data import Dataset


class CALCEBatteryDataset(Dataset):
    """CALCE battery dataset with aging data."""

    def __init__(self, data_dir: str, sequence_length: int = 50, cells: Optional[List[str]] = None,
                 normalize: bool = True, train: bool = True, train_split: float = 0.7):
        """Initialize CALCE dataset."""
        self.data_dir = Path(data_dir)
        self.sequence_length = sequence_length
        self.normalize = normalize

        if cells is None:
            cells = ['CX2_33', 'CX2_34', 'CX2_35', 'CX2_36']

        self.data = self._load_cells(cells)
        self._split_data(train, train_split)

        if normalize:
            self._normalize()

        self.sequences, self.targets = self._create_sequences()

    def _load_cells(self, cells: List[str]):
        """Load CALCE cell data (synthetic for demonstration)."""
        cell_data = {}
        for cell_id in cells:
            num_cycles = np.random.randint(150, 250)
            data = {
                'cycle': np.arange(num_cycles),
                'voltage': np.random.uniform(3.2, 4.2, num_cycles),
                'current': np.random.uniform(-1.5, 1.5, num_cycles),
                'temperature': np.random.uniform(22, 38, num_cycles),
                'capacity': 1.1 * np.exp(-0.008 * np.arange(num_cycles)) + np.random.normal(0, 0.005, num_cycles),
                'soc': np.random.uniform(0.15, 0.95, num_cycles),
                'soh': np.clip(1.0 - 0.004 * np.arange(num_cycles) + np.random.normal(0, 0.008, num_cycles), 0.6, 1.0),
            }
            cell_data[cell_id] = pd.DataFrame(data)
        return cell_data

    def _split_data(self, train: bool, train_split: float):
        """Split into train/test."""
        split_data = {}
        for cell_id, df in self.data.items():
            split_idx = int(len(df) * train_split)
            split_data[cell_id] = df.iloc[:split_idx] if train else df.iloc[split_idx:]
        self.data = split_data

    def _normalize(self):
        """Normalize features."""
        all_data = pd.concat(self.data.values(), ignore_index=True)
        self.stats = {
            'voltage_mean': all_data['voltage'].mean(),
            'voltage_std': all_data['voltage'].std(),
            'current_mean': all_data['current'].mean(),
            'current_std': all_data['current'].std(),
            'temperature_mean': all_data['temperature'].mean(),
            'temperature_std': all_data['temperature'].std(),
        }
        for cell_id in self.data:
            self.data[cell_id]['voltage'] = (self.data[cell_id]['voltage'] - self.stats['voltage_mean']) / self.stats['voltage_std']
            self.data[cell_id]['current'] = (self.data[cell_id]['current'] - self.stats['current_mean']) / self.stats['current_std']
            self.data[cell_id]['temperature'] = (self.data[cell_id]['temperature'] - self.stats['temperature_mean']) / self.stats['temperature_std']

    def _create_sequences(self) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences."""
        sequences, targets = [], []
        for cell_id, df in self.data.items():
            features = df[['voltage', 'current', 'temperature', 'soc']].values
            target_values = df['soh'].values
            for i in range(len(features) - self.sequence_length):
                sequences.append(features[i:i + self.sequence_length])
                targets.append(target_values[i + self.sequence_length])
        return np.array(sequences, dtype=np.float32), np.array(targets, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.FloatTensor(self.sequences[idx]), torch.FloatTensor([self.targets[idx]])
