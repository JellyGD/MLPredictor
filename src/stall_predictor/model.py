from __future__ import annotations

import torch
from torch import nn


class StallPredictorLSTM(nn.Module):
    def __init__(self, input_size: int = 4, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(features)
        last = output[:, -1, :]
        return self.classifier(last).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


class NormalizedStallPredictor(nn.Module):
    def __init__(self, model: nn.Module, feature_mean: torch.Tensor, feature_std: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("feature_mean", feature_mean.reshape(1, 1, -1))
        self.register_buffer("feature_std", feature_std.reshape(1, 1, -1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        normalized = (features - self.feature_mean) / self.feature_std
        return self.model(normalized)
