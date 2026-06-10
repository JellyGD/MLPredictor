from stall_predictor.train import TrainConfig


def test_default_training_config_matches_ten_second_sampling_model() -> None:
    config = TrainConfig(output_dir="unused")

    assert config.sequence_length == 6
    assert config.feature_columns == (
        "bw_mean_10s",
        "bw_var_10s",
        "buffer_now",
        "video_bitrate",
    )
