#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from stall_predictor.data import build_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stall prediction samples from Puffer CSV files.")
    parser.add_argument("--video-sent", required=True, type=Path)
    parser.add_argument("--client-buffer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    samples = build_samples(args.video_sent, args.client_buffer)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    samples.to_csv(args.output, index=False)
    print(f"wrote {len(samples)} samples to {args.output}")


if __name__ == "__main__":
    main()
