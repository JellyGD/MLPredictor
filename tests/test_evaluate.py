from stall_predictor.evaluate import best_threshold, threshold_metrics


def test_threshold_metrics_scores_predictions_at_threshold() -> None:
    metrics = threshold_metrics(labels=[0, 1, 1, 0], probabilities=[0.1, 0.8, 0.4, 0.6], threshold=0.5)

    assert metrics["threshold"] == 0.5
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5


def test_best_threshold_selects_highest_f1() -> None:
    rows = [
        {"threshold": 0.3, "f1": 0.4},
        {"threshold": 0.5, "f1": 0.8},
        {"threshold": 0.7, "f1": 0.6},
    ]

    assert best_threshold(rows)["threshold"] == 0.5
