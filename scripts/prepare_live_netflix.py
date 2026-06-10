#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from stall_predictor.live_netflix import build_live_netflix_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LIVE-Netflix synthetic auxiliary training samples.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sample-interval-seconds", type=float, default=1.0)
    args = parser.parse_args()

    samples = build_live_netflix_samples(
        args.root,
        sample_interval_seconds=args.sample_interval_seconds,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    samples.to_csv(args.output, index=False)
    positive_count = int(samples["stall_next_3s"].sum()) if not samples.empty else 0
    print(
        {
            "rows": int(len(samples)),
            "positive": positive_count,
            "negative": int(len(samples) - positive_count),
            "output": str(args.output),
        }
    )


if __name__ == "__main__":
    main()
