import torch

from stall_predictor.model import NormalizedStallPredictor, StallPredictorLSTM, count_parameters


def test_lstm_outputs_one_logit_per_sequence() -> None:
    model = StallPredictorLSTM(input_size=4, hidden_size=64, num_layers=2)
    output = model(torch.zeros(3, 6, 4))

    assert output.shape == (3,)


def test_default_model_stays_under_parameter_budget() -> None:
    model = StallPredictorLSTM(input_size=4, hidden_size=64, num_layers=2)

    assert count_parameters(model) < 500_000


def test_normalized_wrapper_accepts_raw_feature_sequences() -> None:
    model = StallPredictorLSTM(input_size=4, hidden_size=8, num_layers=1)
    wrapper = NormalizedStallPredictor(model, torch.ones(4), torch.full((4,), 2.0))

    output = wrapper(torch.ones(2, 5, 4))

    assert output.shape == (2,)
