from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from stall_predictor.data import FEATURE_COLUMNS, split_by_session
from stall_predictor.model import StallPredictorLSTM, count_parameters


@dataclass(frozen=True)
class TrainConfig:
    output_dir: Path
    epochs: int = 30
    batch_size: int = 256
    learning_rate: float = 1e-3
    sequence_length: int = 6
    threshold: float = 0.7
    seed: int = 42
    resume_checkpoint: Path | None = None
    feature_columns: tuple[str, ...] = tuple(FEATURE_COLUMNS)


def _make_sequences(
    frame: pd.DataFrame,
    sequence_length: int,
    feature_columns: tuple[str, ...] = tuple(FEATURE_COLUMNS),
) -> tuple[np.ndarray, np.ndarray]:
    sequences: list[np.ndarray] = []
    labels: list[int] = []
    for _, group in frame.sort_values(["session_id", "index", "time"]).groupby(["session_id", "index"], sort=False):
        values = group[list(feature_columns)].to_numpy(dtype=np.float32)
        targets = group["stall_next_3s"].to_numpy(dtype=np.float32)
        for offset in range(sequence_length - 1, len(group)):
            sequences.append(values[offset - sequence_length + 1 : offset + 1])
            labels.append(int(targets[offset]))
    if not sequences:
        raise ValueError("not enough samples to build any sequence")
    return np.stack(sequences), np.asarray(labels, dtype=np.float32)


def _loader(features: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(labels))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _standardize(train_x: np.ndarray, validation_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    flat_train = train_x.reshape(-1, train_x.shape[-1])
    feature_mean = flat_train.mean(axis=0).astype(np.float32)
    feature_std = flat_train.std(axis=0).astype(np.float32)
    feature_std = np.where(feature_std < 1e-6, 1.0, feature_std).astype(np.float32)
    return (
        ((train_x - feature_mean) / feature_std).astype(np.float32),
        ((validation_x - feature_mean) / feature_std).astype(np.float32),
        feature_mean,
        feature_std,
    )


def _evaluate(model: nn.Module, loader: DataLoader, threshold: float) -> dict[str, float]:
    model.eval()
    probabilities: list[float] = []
    labels: list[int] = []
    with torch.no_grad():
        for batch_features, batch_labels in loader:
            logits = model(batch_features)
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            labels.extend(batch_labels.cpu().numpy().astype(int).tolist())
    predictions = [1 if probability >= threshold else 0 for probability in probabilities]
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
    }


def train_from_csv(samples_path: Path, config: TrainConfig) -> dict[str, float | int]:
    torch.manual_seed(config.seed)
    samples = pd.read_csv(samples_path)
    missing_features = [column for column in config.feature_columns if column not in samples]
    if missing_features:
        raise ValueError(f"samples missing feature columns: {missing_features}")
    train_frame, validation_frame = split_by_session(samples, seed=config.seed)
    train_x, train_y = _make_sequences(train_frame, config.sequence_length, config.feature_columns)
    validation_x, validation_y = _make_sequences(validation_frame, config.sequence_length, config.feature_columns)
    train_x, validation_x, feature_mean, feature_std = _standardize(train_x, validation_x)

    model = StallPredictorLSTM(input_size=len(config.feature_columns))
    parameter_count = count_parameters(model)
    if parameter_count >= 500_000:
        raise ValueError(f"model has {parameter_count} parameters, exceeding 500000")

    if config.resume_checkpoint is not None:
        checkpoint = torch.load(config.resume_checkpoint, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"resumed model weights from {config.resume_checkpoint}", flush=True)

    train_loader = _loader(train_x, train_y, config.batch_size, shuffle=True)
    validation_loader = _loader(validation_x, validation_y, config.batch_size, shuffle=False)
    positive_count = float(train_y.sum())
    negative_count = float(len(train_y) - positive_count)
    pos_weight = negative_count / positive_count if positive_count > 0 else 1.0
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, config.epochs + 1):
        started_at = time.perf_counter()
        model.train()
        total_loss = 0.0
        batch_count = 0
        for batch_features, batch_labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
            batch_count += 1
        average_loss = total_loss / max(batch_count, 1)
        elapsed = time.perf_counter() - started_at
        print(f"epoch {epoch}/{config.epochs} loss={average_loss:.6f} elapsed={elapsed:.1f}s", flush=True)
        _save_checkpoint(model, config, feature_mean, feature_std, parameter_count, {}, epoch)

    metrics = _evaluate(model, validation_loader, config.threshold)
    _save_checkpoint(model, config, feature_mean, feature_std, parameter_count, metrics, config.epochs)
    return {"parameter_count": parameter_count, **metrics}


def _save_checkpoint(
    model: nn.Module,
    config: TrainConfig,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    parameter_count: int,
    metrics: dict[str, float],
    epoch: int,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "input_size": len(config.feature_columns),
                "hidden_size": 64,
                "num_layers": 2,
                "sequence_length": config.sequence_length,
                "threshold": config.threshold,
                "feature_columns": list(config.feature_columns),
                "feature_mean": feature_mean.tolist(),
                "feature_std": feature_std.tolist(),
            },
            "metrics": metrics,
            "parameter_count": parameter_count,
            "epoch": epoch,
        },
        config.output_dir / "model.pt",
    )
