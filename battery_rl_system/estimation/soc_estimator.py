"""
LSTM-based SOC (State of Charge) estimation.

Uses time-series of voltage, current, temperature to estimate SOC.
Advantages over traditional methods:
- Adapts to battery aging
- Handles dynamic conditions
- No need for precise OCV curve

Reference:
Chemali et al. (2018). "Long Short-Term Memory Networks for Accurate SOC Estimation"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple
from pathlib import Path


class LSTMSOCEstimator(nn.Module):
    """
    LSTM-based SOC estimator with attention.

    Input features (time series):
    - Voltage
    - Current
    - Temperature
    - Previous SOC estimate

    Architecture:
    - Bidirectional LSTM
    - Self-attention
    - FC output
    """

    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.2
    ):
        """
        Initialize LSTM SOC estimator.

        Args:
            input_dim: Number of input features per timestep
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2,  # Bidirectional
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Output layers
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid()  # Output in [0, 1]
        )

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor [batch, seq_len, input_dim]
            lengths: Actual sequence lengths (for variable-length sequences)

        Returns:
            SOC estimates [batch, seq_len, 1]
        """
        batch_size, seq_len, _ = x.shape

        # LSTM encoding
        if lengths is not None:
            # Pack padded sequences
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            lstm_out, _ = self.lstm(x)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                lstm_out, batch_first=True, total_length=seq_len
            )
        else:
            lstm_out, _ = self.lstm(x)

        # Self-attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)

        # Residual connection
        combined = lstm_out + attn_out

        # Output
        soc = self.fc(combined)

        return soc

    def predict(
        self,
        x: np.ndarray,
        device: str = 'cpu'
    ) -> np.ndarray:
        """
        Predict SOC for input data.

        Args:
            x: Input array [batch, seq_len, input_dim] or [seq_len, input_dim]
            device: Device to run on

        Returns:
            SOC predictions
        """
        self.eval()

        # Add batch dimension if needed
        if x.ndim == 2:
            x = x[np.newaxis, :]

        with torch.no_grad():
            x_tensor = torch.FloatTensor(x).to(device)
            soc = self.forward(x_tensor)
            return soc.cpu().numpy()


class CNNLSTMSOCEstimator(nn.Module):
    """
    CNN-LSTM hybrid for SOC estimation.

    CNN extracts local patterns, LSTM captures temporal dependencies.
    """

    def __init__(
        self,
        input_dim: int = 4,
        cnn_channels: list = [16, 32, 64],
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.2
    ):
        """
        Initialize CNN-LSTM SOC estimator.

        Args:
            input_dim: Number of input features
            cnn_channels: CNN channel dimensions
            lstm_hidden: LSTM hidden dimension
            lstm_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super().__init__()

        # 1D CNN for feature extraction
        cnn_layers = []
        in_channels = input_dim

        for out_channels in cnn_channels:
            cnn_layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_channels = out_channels

        self.cnn = nn.Sequential(*cnn_layers)

        # LSTM
        self.lstm = nn.LSTM(
            input_size=cnn_channels[-1],
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0
        )

        # Output
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input [batch, seq_len, input_dim]

        Returns:
            SOC [batch, seq_len, 1]
        """
        # CNN expects [batch, channels, seq_len]
        x = x.transpose(1, 2)
        cnn_out = self.cnn(x)
        cnn_out = cnn_out.transpose(1, 2)

        # LSTM
        lstm_out, _ = self.lstm(cnn_out)

        # Output
        soc = self.fc(lstm_out)

        return soc


class SOCEstimatorTrainer:
    """
    Trainer for SOC estimation models.

    Handles:
    - Training loop
    - Validation
    - Model checkpointing
    - Early stopping
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = 'cpu',
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5
    ):
        """
        Initialize trainer.

        Args:
            model: SOC estimation model
            device: Device to train on
            learning_rate: Learning rate
            weight_decay: Weight decay for regularization
        """
        self.model = model.to(device)
        self.device = device

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.best_val_loss = float('inf')
        self.patience_counter = 0

    def train_epoch(
        self,
        train_loader: torch.utils.data.DataLoader,
        smoothness_penalty: float = 0.1
    ) -> float:
        """
        Train for one epoch.

        Args:
            train_loader: Training data loader
            smoothness_penalty: Weight for smoothness penalty

        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0

        for batch in train_loader:
            # Unpack batch
            features, targets, lengths = batch

            features = features.to(self.device)
            targets = targets.to(self.device)

            # Forward pass
            predictions = self.model(features, lengths)

            # MSE loss
            mse_loss = F.mse_loss(predictions, targets)

            # Smoothness penalty (discourage jumpy predictions)
            if smoothness_penalty > 0:
                diff = predictions[:, 1:] - predictions[:, :-1]
                smooth_loss = (diff ** 2).mean()
                loss = mse_loss + smoothness_penalty * smooth_loss
            else:
                loss = mse_loss

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(train_loader)

    def validate(
        self,
        val_loader: torch.utils.data.DataLoader
    ) -> Tuple[float, float, float]:
        """
        Validate model.

        Args:
            val_loader: Validation data loader

        Returns:
            RMSE, MAE, max error
        """
        self.model.eval()
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch in val_loader:
                features, targets, lengths = batch

                features = features.to(self.device)
                predictions = self.model(features, lengths)

                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(targets.numpy())

        predictions = np.concatenate(all_predictions, axis=0)
        targets = np.concatenate(all_targets, axis=0)

        # Compute metrics
        errors = np.abs(predictions - targets)
        rmse = np.sqrt(np.mean((predictions - targets) ** 2))
        mae = np.mean(errors)
        max_error = np.max(errors)

        return rmse, mae, max_error

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
        }, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
