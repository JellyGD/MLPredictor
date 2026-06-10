from __future__ import annotations

from pathlib import Path

import torch

from stall_predictor.model import NormalizedStallPredictor, StallPredictorLSTM


def export_onnx(checkpoint_path: Path, output_path: Path, sequence_length: int = 6) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_config = checkpoint.get("config", {})
    model = StallPredictorLSTM(
        input_size=int(model_config.get("input_size", 4)),
        hidden_size=int(model_config.get("hidden_size", 64)),
        num_layers=int(model_config.get("num_layers", 2)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    feature_mean = torch.tensor(model_config.get("feature_mean", [0.0, 0.0, 0.0, 0.0]), dtype=torch.float32)
    feature_std = torch.tensor(model_config.get("feature_std", [1.0, 1.0, 1.0, 1.0]), dtype=torch.float32)
    export_model = NormalizedStallPredictor(model, feature_mean, feature_std)
    export_model.eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, sequence_length, int(model_config.get("input_size", 4)))
    torch.onnx.export(
        export_model,
        dummy,
        output_path,
        input_names=["features"],
        output_names=["stall_logit"],
        dynamic_axes={"features": {0: "batch"}, "stall_logit": {0: "batch"}},
        opset_version=17,
    )
