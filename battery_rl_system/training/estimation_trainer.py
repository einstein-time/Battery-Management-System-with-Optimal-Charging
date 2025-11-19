"""Trainer for SOC/SOH estimation models."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, Optional
from pathlib import Path

from ..utils.logger import Logger


class EstimationTrainer:
    """Trainer for ML-based state estimation models."""

    def __init__(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                 optimizer, criterion, device: str = 'cpu', logger: Optional[Logger] = None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.logger = logger if logger else Logger()
        self.best_val_loss = float('inf')

    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0

        for batch in self.train_loader:
            features, targets = batch
            features, targets = features.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(features)
            loss = self.criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(self.train_loader)

    def validate(self) -> Dict:
        """Validate model."""
        self.model.eval()
        total_loss = 0.0
        predictions, targets_list = [], []

        with torch.no_grad():
            for batch in self.val_loader:
                features, targets = batch
                features, targets = features.to(self.device), targets.to(self.device)

                outputs = self.model(features)
                loss = self.criterion(outputs, targets)

                total_loss += loss.item()
                predictions.append(outputs.cpu().numpy())
                targets_list.append(targets.cpu().numpy())

        predictions = np.concatenate(predictions)
        targets_all = np.concatenate(targets_list)

        rmse = np.sqrt(np.mean((predictions - targets_all) ** 2))
        mae = np.mean(np.abs(predictions - targets_all))

        return {'val_loss': total_loss / len(self.val_loader), 'rmse': rmse, 'mae': mae}

    def train(self, num_epochs: int, save_dir: str = './checkpoints') -> Dict:
        """Train model for multiple epochs."""
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        for epoch in range(num_epochs):
            train_loss = self.train_epoch()
            val_metrics = self.validate()

            self.logger.log('train/loss', train_loss, epoch)
            self.logger.log('val/loss', val_metrics['val_loss'], epoch)
            self.logger.log('val/rmse', val_metrics['rmse'], epoch)
            self.logger.log('val/mae', val_metrics['mae'], epoch)

            self.logger.print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f} | Val RMSE: {val_metrics['rmse']:.4f}")

            if val_metrics['val_loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['val_loss']
                torch.save(self.model.state_dict(), Path(save_dir) / 'best_model.pt')

        return {'best_val_loss': self.best_val_loss}
