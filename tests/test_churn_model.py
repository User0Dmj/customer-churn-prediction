import pandas as pd
import pytest

from src.churn_model import encode_target, make_demo_data, train_evaluate


def test_demo_data_is_reproducible():
    first = make_demo_data(n_rows=100, random_state=7)
    second = make_demo_data(n_rows=100, random_state=7)

    pd.testing.assert_frame_equal(first, second)


def test_encode_target_supports_common_binary_labels():
    values = encode_target(pd.Series(["Yes", "No", "Churned", "Stayed"]))
    assert values.tolist() == [1, 0, 1, 0]
    assert encode_target(pd.Series([1.0, 0.0])).tolist() == [1, 0]


def test_encode_target_rejects_unknown_labels():
    with pytest.raises(ValueError):
        encode_target(pd.Series(["Maybe", "No"]))


def test_training_returns_holdout_metrics_and_explanations():
    data = make_demo_data(n_rows=500, random_state=11)
    result = train_evaluate(data, target_column="Churn")

    assert set(result.metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert all(0.0 <= value <= 1.0 for value in result.metrics.values())
    assert result.confusion.shape == (2, 2)
    assert not result.feature_importance.empty
    assert result.test_rows > 0


def test_training_rejects_missing_target_column():
    data = make_demo_data(n_rows=100)
    with pytest.raises(ValueError):
        train_evaluate(data, target_column="missing")
