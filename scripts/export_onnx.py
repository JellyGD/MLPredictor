#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from stall_predictor.export import export_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained stall predictor checkpoint to ONNX.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sequence-length", type=int, default=6)
    args = parser.parse_args()

    export_onnx(args.checkpoint, args.output, sequence_length=args.sequence_length)
    print(f"wrote ONNX model to {args.output}")


if __name__ == "__main__":
    main()
