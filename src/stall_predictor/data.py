from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

NANOSECONDS_PER_SECOND = 1_000_000_000
PUFFER_CHUNK_SECONDS = 2.002

VIDEO_SENT_COLUMNS = [
    "time",
    "session_id",
    "index",
    "expt_id",
    "channel",
    "video_ts",
    "format",
    "size",
    "ssim_index",
    "cwnd",
    "in_flight",
    "min_rtt",
    "rtt",
    "delivery_rate",
    "buffer",
    "cum_rebuf",
]

CLIENT_BUFFER_COLUMNS = [
    "time",
    "session_id",
    "index",
    "expt_id",
    "channel",
    "event",
    "buffer",
    "cum_rebuf",
]

FEATURE_COLUMNS = [
    "bw_mean_10s",
    "bw_var_10s",
    "buffer_now",
    "video_bitrate",
]


def _csv_compression(path: Path) -> str | None:
    with path.open("rb") as handle:
        return "gzip" if handle.read(2) == b"\x1f\x8b" else None


def _read_csv(path: Path, fallback_columns: list[str]) -> pd.DataFrame:
    compression = _csv_compression(path)
    first = pd.read_csv(path, nrows=1, compression=compression)
    if set(["time", "session_id", "index"]).issubset(first.columns):
        return pd.read_csv(path, compression=compression)
    if set(["time (ns GMT)", "session_id", "index"]).issubset(first.columns):
        return pd.read_csv(path, compression=compression).rename(columns={"time (ns GMT)": "time"})
    return pd.read_csv(path, header=None, names=fallback_columns, compression=compression)


def _stream_key(frame: pd.DataFrame) -> pd.Series:
    return frame["session_id"].astype(str) + "::" + frame["index"].astype(str)


def _numeric(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    copy = frame.copy()
    for column in columns:
        if column in copy:
            copy[column] = pd.to_numeric(copy[column], errors="coerce")
    return copy


def _window_suffix(seconds: float) -> str:
    if seconds.is_integer():
        return f"{int(seconds)}s"
    return f"{seconds:g}s".replace(".", "p")


def build_samples(
    video_sent_path: Path,
    client_buffer_path: Path,
    history_seconds: float = 10.0,
    horizon_seconds: float = 3.0,
) -> pd.DataFrame:
    video_sent = _numeric(
        _read_csv(video_sent_path, VIDEO_SENT_COLUMNS),
        ["time", "index", "delivery_rate", "buffer", "cum_rebuf", "size", "rtt"],
    )
    client_buffer = _numeric(
        _read_csv(client_buffer_path, CLIENT_BUFFER_COLUMNS),
        ["time", "index", "buffer", "cum_rebuf"],
    )

    video_sent = video_sent.dropna(subset=["time", "session_id", "index", "delivery_rate", "size"])
    client_buffer = client_buffer.dropna(subset=["time", "session_id", "index", "buffer", "cum_rebuf"])
    video_sent["stream_key"] = _stream_key(video_sent)
    client_buffer["stream_key"] = _stream_key(client_buffer)
    video_sent = video_sent.sort_values(["stream_key", "time"])
    client_buffer = client_buffer.sort_values(["stream_key", "time"])

    history_ns = int(history_seconds * NANOSECONDS_PER_SECOND)
    horizon_ns = int(horizon_seconds * NANOSECONDS_PER_SECOND)
    sample_events = client_buffer[client_buffer["event"].isin(["timer", "startup", "play"])].copy()

    history_suffix = _window_suffix(history_seconds)
    bw_mean_column = f"bw_mean_{history_suffix}"
    bw_var_column = f"bw_var_{history_suffix}"
    rtt_mean_column = f"rtt_mean_{history_suffix}"
    buffer_delta_column = f"buffer_delta_{history_suffix}"
    bw_to_bitrate_ratio_column = f"bw_to_bitrate_ratio_{history_suffix}"
    rows: list[dict[str, float | int | str]] = []
    sent_by_stream = {key: group for key, group in video_sent.groupby("stream_key", sort=False)}
    buffer_by_stream = {key: group for key, group in client_buffer.groupby("stream_key", sort=False)}

    for stream_key, events in sample_events.groupby("stream_key", sort=False):
        sent = sent_by_stream.get(stream_key)
        future_events = buffer_by_stream.get(stream_key)
        if sent is None or future_events is None:
            continue

        sent_times = sent["time"].to_numpy(dtype=np.int64)
        sent_rates = sent["delivery_rate"].to_numpy(dtype=float)
        sent_sizes = sent["size"].to_numpy(dtype=float)
        sent_rtts = sent["rtt"].to_numpy(dtype=float) if "rtt" in sent else np.zeros(len(sent), dtype=float)
        rate_prefix = np.concatenate([[0.0], np.cumsum(sent_rates)])
        square_prefix = np.concatenate([[0.0], np.cumsum(sent_rates * sent_rates)])
        rtt_prefix = np.concatenate([[0.0], np.cumsum(sent_rtts)])

        future_times = future_events["time"].to_numpy(dtype=np.int64)
        buffer_values = future_events["buffer"].to_numpy(dtype=float)
        future_rebuffers = (future_events["event"].to_numpy() == "rebuffer").astype(np.int64)
        future_rebuffer_prefix = np.concatenate([[0], np.cumsum(future_rebuffers)])
        future_cum_rebuf = future_events["cum_rebuf"].to_numpy(dtype=float)
        future_cum_rebuf_suffix_max = np.maximum.accumulate(future_cum_rebuf[::-1])[::-1]

        for event in events.itertuples(index=False):
            history_left = np.searchsorted(sent_times, int(event.time) - history_ns, side="left")
            history_right = np.searchsorted(sent_times, int(event.time), side="right")
            history_count = history_right - history_left
            if history_count <= 0:
                continue

            rate_sum = rate_prefix[history_right] - rate_prefix[history_left]
            square_sum = square_prefix[history_right] - square_prefix[history_left]
            rtt_sum = rtt_prefix[history_right] - rtt_prefix[history_left]
            bw_mean = rate_sum / history_count
            if history_count > 1:
                bw_var = (square_sum - (rate_sum * rate_sum / history_count)) / (history_count - 1)
            else:
                bw_var = 0.0

            future_left = np.searchsorted(future_times, int(event.time), side="right")
            future_right = np.searchsorted(future_times, int(event.time) + horizon_ns, side="right")
            rebuffer_count = future_rebuffer_prefix[future_right] - future_rebuffer_prefix[future_left]
            has_rebuffer_event = rebuffer_count > 0
            has_cum_rebuf_increase = (
                future_left < future_right and future_cum_rebuf_suffix_max[future_left] > float(event.cum_rebuf)
            )

            latest_chunk_index = history_right - 1
            video_bitrate = float(sent_sizes[latest_chunk_index] * 8.0 / PUFFER_CHUNK_SECONDS)
            buffer_history_left = np.searchsorted(future_times, int(event.time) - history_ns, side="left")
            buffer_history_right = np.searchsorted(future_times, int(event.time), side="right")
            if buffer_history_right > buffer_history_left:
                buffer_delta = float(event.buffer) - float(buffer_values[buffer_history_left])
            else:
                buffer_delta = 0.0
            bw_to_bitrate_ratio = float((bw_mean * 8.0) / video_bitrate) if video_bitrate > 0 else 0.0
            rows.append(
                {
                    "time": int(event.time),
                    "session_id": str(event.session_id),
                    "index": int(event.index),
                    bw_mean_column: float(bw_mean),
                    bw_var_column: float(max(bw_var, 0.0)),
                    "buffer_now": float(event.buffer),
                    "video_bitrate": video_bitrate,
                    rtt_mean_column: float(rtt_sum / history_count),
                    buffer_delta_column: buffer_delta,
                    bw_to_bitrate_ratio_column: bw_to_bitrate_ratio,
                    "stall_next_3s": int(has_rebuffer_event or has_cum_rebuf_increase),
                }
            )

    return pd.DataFrame(rows)


def split_by_session(
    samples: pd.DataFrame,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if "session_id" not in samples:
        raise ValueError("samples must contain a session_id column")

    sessions = np.array(sorted(samples["session_id"].astype(str).unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(sessions)
    split_index = max(1, min(len(sessions) - 1, int(round(len(sessions) * train_ratio))))
    train_sessions = set(sessions[:split_index])

    train = samples[samples["session_id"].astype(str).isin(train_sessions)].reset_index(drop=True)
    validation = samples[~samples["session_id"].astype(str).isin(train_sessions)].reset_index(drop=True)
    return train, validation
