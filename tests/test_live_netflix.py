from pathlib import Path

import numpy as np
import scipy.io as sio

from stall_predictor.live_netflix import build_live_netflix_samples


def test_build_live_netflix_samples_labels_future_rebuffer_and_outputs_training_columns(tmp_path: Path) -> None:
    root = tmp_path / "live"
    public = root / "LIVE_NFLX_PublicData_Release"
    public.mkdir(parents=True)

    sio.savemat(
        root / "LIVE_NFLX_Network_Impairments.mat",
        {
            "LIVE_NFLX_Network_Impairments": np.array(
                [
                    [
                        "content_1_seq_1.yuv",
                        np.array([40, 41, 42, 43, 44, 45]),
                        np.array([120, 121, 122, 123, 124, 125]),
                    ]
                ],
                dtype=object,
            )
        },
    )
    sio.savemat(public / "content_1_seq_1.mat", {"Nframes": 240, "vid_fps": 24, "ns": 1, "ds": 0.25, "lt": 0.25})

    samples = build_live_netflix_samples(root, sample_interval_seconds=1.0, horizon_seconds=3.0)

    assert set(
        [
            "time",
            "session_id",
            "index",
            "bw_mean_10s",
            "bw_var_10s",
            "buffer_now",
            "video_bitrate",
            "stall_next_3s",
            "source",
        ]
    ).issubset(samples.columns)
    assert samples["source"].unique().tolist() == ["live_netflix_synthetic"]
    assert samples["session_id"].unique().tolist() == ["live_netflix_content_1_seq_1"]

    before_stall = samples[samples["time"].between(2.0, 5.0)]
    assert before_stall["stall_next_3s"].max() == 1

    stable = samples[samples["time"] == 0.0].iloc[0]
    risky = samples[samples["time"] == 4.0].iloc[0]
    assert risky["buffer_now"] < stable["buffer_now"]
    assert risky["bw_mean_10s"] < stable["bw_mean_10s"]
    assert risky["bw_var_10s"] > stable["bw_var_10s"]
