import gzip
from pathlib import Path

import pandas as pd

from stall_predictor.data import build_samples, split_by_session


def test_build_samples_computes_window_features_and_future_stall_label(tmp_path: Path) -> None:
    video_sent = tmp_path / "video_sent.csv"
    client_buffer = tmp_path / "client_buffer.csv"

    pd.DataFrame(
        [
            {
                "time": 0,
                "session_id": "s1",
                "index": 1,
                "delivery_rate": 1000.0,
                "buffer": 4.0,
                "cum_rebuf": 0.0,
                "size": 250_250,
                "rtt": 10.0,
            },
            {
                "time": 2_000_000_000,
                "session_id": "s1",
                "index": 1,
                "delivery_rate": 3000.0,
                "buffer": 3.0,
                "cum_rebuf": 0.0,
                "size": 500_500,
                "rtt": 30.0,
            },
            {
                "time": 4_000_000_000,
                "session_id": "s1",
                "index": 1,
                "delivery_rate": 5000.0,
                "buffer": 2.0,
                "cum_rebuf": 0.0,
                "size": 751_000,
                "rtt": 50.0,
            },
        ]
    ).to_csv(video_sent, index=False)

    pd.DataFrame(
        [
            {
                "time": 0,
                "session_id": "s1",
                "index": 1,
                "event": "init",
                "buffer": 5.0,
                "cum_rebuf": 0.0,
            },
            {
                "time": 4_000_000_000,
                "session_id": "s1",
                "index": 1,
                "event": "timer",
                "buffer": 2.0,
                "cum_rebuf": 0.0,
            },
            {
                "time": 6_000_000_000,
                "session_id": "s1",
                "index": 1,
                "event": "rebuffer",
                "buffer": 0.0,
                "cum_rebuf": 0.5,
            },
        ]
    ).to_csv(client_buffer, index=False)

    samples = build_samples(video_sent, client_buffer)

    assert len(samples) == 1
    row = samples.iloc[0]
    assert row["session_id"] == "s1"
    assert row["bw_mean_10s"] == 3000.0
    assert row["bw_var_10s"] == 4_000_000.0
    assert row["buffer_now"] == 2.0
    assert abs(row["video_bitrate"] - 3_000_999.000999001) < 1e-6
    assert row["rtt_mean_10s"] == 30.0
    assert row["buffer_delta_10s"] == -3.0
    assert abs(row["bw_to_bitrate_ratio_10s"] - 0.00799733688415446) < 1e-12
    assert row["stall_next_3s"] == 1


def test_split_by_session_keeps_sessions_in_only_one_side() -> None:
    samples = pd.DataFrame(
        {
            "session_id": ["a", "a", "b", "b", "c"],
            "bw_mean_10s": [1, 2, 3, 4, 5],
            "stall_next_3s": [0, 0, 1, 0, 1],
        }
    )

    train, validation = split_by_session(samples, train_ratio=0.67, seed=123)

    train_sessions = set(train["session_id"])
    validation_sessions = set(validation["session_id"])
    assert train_sessions
    assert validation_sessions
    assert train_sessions.isdisjoint(validation_sessions)


def test_build_samples_accepts_puffer_time_header(tmp_path: Path) -> None:
    video_sent = tmp_path / "video_sent.csv"
    client_buffer = tmp_path / "client_buffer.csv"

    pd.DataFrame(
        [
            {
                "time (ns GMT)": 0,
                "session_id": "s1",
                "index": 1,
                "delivery_rate": 1000.0,
                "buffer": 2.0,
                "cum_rebuf": 0.0,
                "size": 250_250,
            }
        ]
    ).to_csv(video_sent, index=False)
    pd.DataFrame(
        [
            {
                "time (ns GMT)": 0,
                "session_id": "s1",
                "index": 1,
                "event": "startup",
                "buffer": 2.0,
                "cum_rebuf": 0.0,
            }
        ]
    ).to_csv(client_buffer, index=False)

    samples = build_samples(video_sent, client_buffer)

    assert len(samples) == 1
    assert samples.iloc[0]["time"] == 0


def test_build_samples_accepts_gzipped_csv_with_plain_csv_extension(tmp_path: Path) -> None:
    video_sent = tmp_path / "video_sent.csv"
    client_buffer = tmp_path / "client_buffer.csv"

    video_frame = pd.DataFrame(
        [
            {
                "time": 0,
                "session_id": "s1",
                "index": 1,
                "delivery_rate": 1000.0,
                "buffer": 2.0,
                "cum_rebuf": 0.0,
                "size": 250_250,
            }
        ]
    )
    buffer_frame = pd.DataFrame(
        [
            {
                "time": 0,
                "session_id": "s1",
                "index": 1,
                "event": "startup",
                "buffer": 2.0,
                "cum_rebuf": 0.0,
            }
        ]
    )
    with gzip.open(video_sent, "wt") as handle:
        video_frame.to_csv(handle, index=False)
    with gzip.open(client_buffer, "wt") as handle:
        buffer_frame.to_csv(handle, index=False)

    samples = build_samples(video_sent, client_buffer)

    assert len(samples) == 1
    assert samples.iloc[0]["bw_mean_10s"] == 1000.0
