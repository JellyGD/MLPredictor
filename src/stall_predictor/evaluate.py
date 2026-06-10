from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from stall_predictor.data import FEATURE_COLUMNS, split_by_session
from stall_predictor.model import NormalizedStallPredictor, StallPredictorLSTM
from stall_predictor.train import _make_sequences


def threshold_metrics(labels: Iterable[int], probabilities: Iterable[float], threshold: float) -> dict[str, float]:
    label_list = list(labels)
    probability_list = list(probabilities)
    predictions = [1 if probability >= threshold else 0 for probability in probability_list]
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(label_list, predictions)),
        "precision": float(precision_score(label_list, predictions, zero_division=0)),
        "recall": float(recall_score(label_list, predictions, zero_division=0)),
        "f1": float(f1_score(label_list, predictions, zero_division=0)),
    }


def best_threshold(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("rows must not be empty")
    return max(rows, key=lambda row: (row["f1"], row.get("recall", 0.0), row.get("precision", 0.0)))


def evaluate_checkpoint(
    samples_path: Path,
    checkpoint_path: Path,
    thresholds: Iterable[float],
    batch_size: int = 4096,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_config = checkpoint["config"]
    samples = pd.read_csv(samples_path)
    _, validation_frame = split_by_session(samples)
    feature_columns = tuple(model_config.get("feature_columns", FEATURE_COLUMNS))
    validation_x, validation_y = _make_sequences(validation_frame, int(model_config["sequence_length"]), feature_columns)

    base_model = StallPredictorLSTM(
        input_size=len(feature_columns),
        hidden_size=int(model_config.get("hidden_size", 64)),
        num_layers=int(model_config.get("num_layers", 2)),
    )
    base_model.load_state_dict(checkpoint["model_state_dict"])
    model = NormalizedStallPredictor(
        base_model,
        torch.tensor(model_config["feature_mean"], dtype=torch.float32),
        torch.tensor(model_config["feature_std"], dtype=torch.float32),
    )
    model.eval()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(validation_x.astype(np.float32)), torch.from_numpy(validation_y.astype(np.float32))),
        batch_size=batch_size,
        shuffle=False,
    )
    probabilities: list[float] = []
    labels: list[int] = []
    with torch.no_grad():
        for batch_features, batch_labels in loader:
            logits = model(batch_features)
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            labels.extend(batch_labels.cpu().numpy().astype(int).tolist())

    rows = [threshold_metrics(labels, probabilities, threshold) for threshold in thresholds]
    return rows, best_threshold(rows)
