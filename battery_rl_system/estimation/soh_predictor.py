"""
Transformer-based SOH (State of Health) prediction.

Predicts battery degradation and remaining useful life using
transformer architecture with self-attention.
"""

import torch
import torch.nn as nn
import math
import numpy as np
from typing import Optional


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerSOHPredictor(nn.Module):
    """
    Transformer-based SOH predictor.

    Uses cycling history to predict future SOH.
    """

    def __init__(
        self,
        input_dim: int = 8,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        predict_uncertainty: bool = True
    ):
        super().__init__()
        self.predict_uncertainty = predict_uncertainty

        # Input embedding
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output heads
        if predict_uncertainty:
            self.mean_head = nn.Linear(d_model, 1)
            self.std_head = nn.Linear(d_model, 1)
        else:
            self.output_head = nn.Sequential(
                nn.Linear(d_model, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, 1),
                nn.Sigmoid()
            )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        Forward pass.

        Args:
            x: Input [batch, seq_len, input_dim]
            mask: Attention mask

        Returns:
            SOH prediction (and uncertainty if enabled)
        """
        # Embed input
        x = self.input_embedding(x)
        x = self.pos_encoder(x)

        # Transformer
        x = self.transformer(x, src_key_padding_mask=mask)

        # Use last timestep for prediction
        x = x[:, -1, :]

        if self.predict_uncertainty:
            mean = torch.sigmoid(self.mean_head(x))
            log_std = self.std_head(x)
            std = torch.exp(log_std)
            return mean, std
        else:
            return self.output_head(x)


class MLPSOHPredictor(nn.Module):
    """Simple MLP-based SOH predictor."""

    def __init__(self, input_dim: int = 8, hidden_dims: list = [256, 128, 64]):
        super().__init__()
        layers = []
        in_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.2)])
            in_dim = hidden_dim
        layers.extend([nn.Linear(hidden_dims[-1], 1), nn.Sigmoid()])
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        return self.network(x)
