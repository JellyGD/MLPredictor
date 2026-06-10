#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stall_predictor.evaluate import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan decision thresholds for a trained stall predictor.")
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start", type=float, default=0.1)
    parser.add_argument("--stop", type=float, default=0.95)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()

    thresholds = np.arange(args.start, args.stop + args.step / 2, args.step)
    rows, best = evaluate_checkpoint(args.samples, args.checkpoint, thresholds, batch_size=args.batch_size)
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("best", best)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
