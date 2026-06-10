#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from stall_predictor.data import FEATURE_COLUMNS
from stall_predictor.train import TrainConfig, train_from_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the stall prediction LSTM.")
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument(
        "--features",
        default=",".join(FEATURE_COLUMNS),
        help="Comma-separated feature columns to train with.",
    )
    args = parser.parse_args()

    metrics = train_from_csv(
        args.samples,
        TrainConfig(
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            resume_checkpoint=args.resume_checkpoint,
            feature_columns=tuple(column.strip() for column in args.features.split(",") if column.strip()),
        ),
    )
    print(metrics)


if __name__ == "__main__":
    main()
