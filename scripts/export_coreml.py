#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import coremltools as ct
import torch

from stall_predictor.model import NormalizedStallPredictor, StallPredictorLSTM


class ProbabilityWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(features))


def export_coreml(checkpoint_path: Path, output_path: Path, sequence_length: int = 6) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_config = checkpoint["config"]
    input_size = int(model_config.get("input_size", 4))
    model = StallPredictorLSTM(
        input_size=input_size,
        hidden_size=int(model_config.get("hidden_size", 64)),
        num_layers=int(model_config.get("num_layers", 2)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    wrapped = NormalizedStallPredictor(
        model,
        torch.tensor(model_config["feature_mean"], dtype=torch.float32),
        torch.tensor(model_config["feature_std"], dtype=torch.float32),
    )
    probability_model = ProbabilityWrapper(wrapped)
    probability_model.eval()

    example = torch.zeros(1, sequence_length, input_size, dtype=torch.float32)
    traced = torch.jit.trace(probability_model, example)
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="features", shape=example.shape)],
        outputs=[ct.TensorType(name="stall_probability")],
        minimum_deployment_target=ct.target.iOS16,
        compute_units=ct.ComputeUnit.CPU_ONLY,
        compute_precision=ct.precision.FLOAT32,
    )
    mlmodel.short_description = "Lightweight LSTM model for predicting playback stall risk."
    mlmodel.input_description["features"] = "Raw feature tensor shaped [1, 6, 4]."
    mlmodel.output_description["stall_probability"] = "Single probability in [0, 1]."
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained stall predictor checkpoint to Core ML.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sequence-length", type=int, default=6)
    args = parser.parse_args()

    export_coreml(args.checkpoint, args.output, sequence_length=args.sequence_length)
    print(f"wrote Core ML model to {args.output}")


if __name__ == "__main__":
    main()
