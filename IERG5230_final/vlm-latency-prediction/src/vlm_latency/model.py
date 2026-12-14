from __future__ import annotations

import torch
from torch import nn


class HistoryLSTMRegressor(nn.Module):
    def __init__(
        self,
        history_dim: int,
        current_dim: int,
        hidden_dim: int = 48,
        num_layers: int = 1,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=history_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + current_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, history: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(history)
        representation = torch.cat([hidden[-1], current], dim=1)
        return self.head(representation).squeeze(1)

