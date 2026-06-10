from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
import scipy.io as sio

from stall_predictor.data import FEATURE_COLUMNS

DEFAULT_HISTORY_SECONDS = 10.0
DEFAULT_HORIZON_SECONDS = 3.0
SYNTHETIC_SOURCE = "live_netflix_synthetic"


def build_live_netflix_samples(
    root: Path,
    sample_interval_seconds: float = 1.0,
    history_seconds: float = DEFAULT_HISTORY_SECONDS,
    horizon_seconds: float = DEFAULT_HORIZON_SECONDS,
) -> pd.DataFrame:
    """Convert LIVE-Netflix impairment annotations into synthetic training rows.

    LIVE-Netflix does not contain real player throughput or buffer telemetry.
    The generated feature values are therefore intentionally synthetic and are
    useful as auxiliary positive examples, not as a replacement for session logs.
    """

    root = Path(root)
    impairment_path = root / "LIVE_NFLX_Network_Impairments.mat"
    public_dir = root / "LIVE_NFLX_PublicData_Release"
    impairments = sio.loadmat(impairment_path, squeeze_me=True, struct_as_record=False)[
        "LIVE_NFLX_Network_Impairments"
    ]

    rows: list[dict[str, float | int | str]] = []
    impairment_rows = np.asarray(impairments, dtype=object)
    if impairment_rows.ndim == 1:
        impairment_rows = impairment_rows.reshape(1, 3)
    for name_value, low_frames_value, rebuffer_frames_value in impairment_rows:
        video_name = str(name_value)
        stem = Path(video_name).stem
        metadata_path = public_dir / f"{stem}.mat"
        if not metadata_path.exists():
            continue

        metadata = sio.loadmat(metadata_path, squeeze_me=True, struct_as_record=False)
        fps = float(metadata["vid_fps"])
        nframes = int(metadata["Nframes"])
        duration_seconds = nframes / fps
        low_times = _frame_times(low_frames_value, fps)
        rebuffer_times = _frame_times(rebuffer_frames_value, fps)
        rebuffer_event_starts = _event_start_times(rebuffer_frames_value, fps)
        session_id = f"live_netflix_{stem}"
        sequence_index = _sequence_index(stem)

        for time_seconds in np.arange(0.0, duration_seconds, sample_interval_seconds):
            next_rebuffer_distance = _next_event_distance(time_seconds, rebuffer_event_starts)
            low_ratio = _history_ratio(low_times, time_seconds, history_seconds, fps)
            in_low_bitrate = _has_time_in_window(low_times, time_seconds, sample_interval_seconds)
            stall_next = _has_time_in_window(rebuffer_times, time_seconds, horizon_seconds)
            near_stall = 0.0
            if next_rebuffer_distance is not None:
                near_stall = max(0.0, min(1.0, (history_seconds - next_rebuffer_distance) / history_seconds))
            rows.append(
                {
                    "time": float(time_seconds),
                    "session_id": session_id,
                    "index": sequence_index,
                    **_synthetic_features(
                        near_stall=near_stall,
                        low_ratio=low_ratio,
                        in_low_bitrate=in_low_bitrate,
                        next_rebuffer_distance=next_rebuffer_distance,
                    ),
                    "stall_next_3s": int(stall_next),
                    "source": SYNTHETIC_SOURCE,
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["time", "session_id", "index", *FEATURE_COLUMNS, "stall_next_3s", "source"])
    return frame.sort_values(["session_id", "index", "time"]).reset_index(drop=True)


def _synthetic_features(
    *,
    near_stall: float,
    low_ratio: float,
    in_low_bitrate: bool,
    next_rebuffer_distance: float | None,
) -> dict[str, float]:
    normal_bitrate = 3_000_000.0
    low_bitrate = 250_000.0
    video_bitrate = low_bitrate if in_low_bitrate else normal_bitrate
    pressure = min(1.0, near_stall + low_ratio)
    bandwidth_multiplier = max(0.18, 1.6 - 1.2 * near_stall - 0.8 * low_ratio)
    bw_mean = max(20_000.0, (video_bitrate / 8.0) * bandwidth_multiplier)
    volatility = 0.05 + 0.75 * pressure
    if next_rebuffer_distance is None:
        buffer_now = 8.0 + 2.0 * (1.0 - low_ratio)
    else:
        buffer_now = max(0.05, min(10.0, next_rebuffer_distance))
    variance_base = normal_bitrate / 8.0
    return {
        "bw_mean_10s": float(bw_mean),
        "bw_var_10s": float((variance_base * volatility) ** 2),
        "buffer_now": float(buffer_now),
        "video_bitrate": float(video_bitrate),
    }


def _frame_times(value: object, fps: float) -> np.ndarray:
    frames = _frames(value)
    if len(frames) == 0:
        return np.asarray([], dtype=float)
    return frames.astype(float) / fps


def _frames(value: object) -> np.ndarray:
    array = np.asarray(value)
    if array.size == 0:
        return np.asarray([], dtype=np.int64)
    return array.astype(np.int64).reshape(-1)


def _event_start_times(value: object, fps: float) -> np.ndarray:
    frames = _frames(value)
    if len(frames) == 0:
        return np.asarray([], dtype=float)
    starts = np.concatenate([[frames[0]], frames[1:][np.diff(frames) > 1]])
    return starts.astype(float) / fps


def _history_ratio(times: np.ndarray, time_seconds: float, history_seconds: float, fps: float) -> float:
    if len(times) == 0:
        return 0.0
    left = time_seconds - history_seconds
    count = int(np.count_nonzero((times >= left) & (times <= time_seconds)))
    return min(1.0, count / max(history_seconds * fps, 1.0))


def _has_time_in_window(times: np.ndarray, time_seconds: float, window_seconds: float) -> bool:
    if len(times) == 0:
        return False
    right = time_seconds + window_seconds
    return bool(np.any((times >= time_seconds) & (times <= right)))


def _next_event_distance(time_seconds: float, event_starts: np.ndarray) -> float | None:
    if len(event_starts) == 0:
        return None
    future = event_starts[event_starts >= time_seconds]
    if len(future) == 0:
        return None
    return float(future[0] - time_seconds)


def _sequence_index(stem: str) -> int:
    match = re.search(r"_seq_(\d+)$", stem)
    return int(match.group(1)) if match else 0
