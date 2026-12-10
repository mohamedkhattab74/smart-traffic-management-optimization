import numpy as np
import pytest
from sklearn.model_selection import GroupKFold

from traffic.prediction import (
    FEATURE_COLUMNS, PredictionProvider, _metric_values, _wilcoxon_safe, build_dataset,
    expected_rate_targets, features_at, predict_from_features, target_at,
)
from traffic.scenarios import generate_arrivals, make_scenarios


def test_features_use_known_past_windows_and_no_future_values():
    arrivals = np.zeros((8, 1800), dtype=np.int16)
    arrivals[0, 0:30] = 1
    arrivals[4, 10:60] = 1
    t = 60
    feature = features_at(arrivals, t, 0)
    assert feature["c30"] == 30
    assert feature["c60"] == 80
    assert feature["c120"] == 80
    assert feature["trend"] == 80
    changed = arrivals.copy()
    changed[:, t:] = 123
    assert features_at(changed, t, 0) == feature


def test_target_window_and_dataset_shape():
    arrivals = np.zeros((8, 1800), dtype=np.int16)
    arrivals[0, 100:160] = 1
    arrivals[4, 165:170] = 1
    assert target_at(arrivals, 100, 0) == 60
    assert target_at(arrivals, 110, 0) == 55
    scenario = make_scenarios("pred_train")[0]
    data = build_dataset([(scenario, arrivals)])
    assert data.shape[0] == 349 * 4
    assert len(FEATURE_COLUMNS) == 11


def test_group_folds_do_not_split_scenarios():
    scenarios = make_scenarios("pred_train")[:7]
    data = build_dataset([(scenario, generate_arrivals(scenario)) for scenario in scenarios])
    groups = data["scenario_id"].to_numpy()
    dummy_x = np.zeros((len(data), 1))
    for train_ix, hold_ix in GroupKFold(n_splits=5).split(dummy_x, groups=groups):
        assert set(groups[train_ix]).isdisjoint(groups[hold_ix])


def test_oracle_is_conditional_rate_not_observed_future_counts():
    scenario = next(s for s in make_scenarios("test") if s.pattern == "heavy_left")
    oracle = expected_rate_targets(scenario)
    counts = generate_arrivals(scenario)
    observed = np.array([[target_at(counts, t, phase) for phase in range(4)]
                         for t in range(0, 1741, 5)])
    assert oracle.shape == (349, 4)
    assert np.all(oracle >= 0)
    assert not np.array_equal(oracle, observed)


def test_metrics_constant_target_and_zero_difference_are_finite():
    assert _metric_values(np.array([0, 0]), np.array([0, 0])) == (0.0, 0.0, 1.0)
    assert _metric_values(np.array([0, 0]), np.array([1, 0]))[2] == 0.0
    assert _wilcoxon_safe(np.array([1, 2]), np.array([1, 2])) == (0.0, 1.0)


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        return np.full(len(features), self.value, dtype=float)


class LinearStack:
    coef_ = np.array([0.2, 0.3, 0.5])
    intercept_ = 0.25

    def predict(self, matrix):
        return matrix @ self.coef_ + self.intercept_


def dummy_bundle():
    return {"models": {"RF": ConstantModel(3), "HGB": ConstantModel(4), "Ridge": ConstantModel(5)},
            "stack": LinearStack(), "model_names": ("RF", "HGB", "Ridge"),
            "validation_model_mae": {"RF": 2.0, "HGB": 1.0, "Ridge": 0.5}}


def test_stacking_weights_and_prediction_provider_contract():
    bundle = dummy_bundle()
    x = np.zeros((3, 11))
    predictions = predict_from_features(bundle, x)
    manual = 0.2 * predictions["RF"] + 0.3 * predictions["HGB"] + 0.5 * predictions["Ridge"] + 0.25
    np.testing.assert_allclose(predictions["Stacking"], manual)
    assert np.all(bundle["stack"].coef_ >= 0)

    scenario = make_scenarios("val")[0]
    cache = PredictionProvider(bundle).predict_scenario(scenario, generate_arrivals(scenario))
    assert cache.shape == (349, 4)
    assert np.all(np.isfinite(cache)) and np.all(cache >= 0)
    with pytest.raises(ValueError, match="shape"):
        PredictionProvider(bundle).predict_scenario(scenario, np.empty((0, 0)))


def test_oracle_does_not_claim_to_beat_persistence():
    # This is a semantic regression check: no implementation assertion imposes an MAE ordering.
    from pathlib import Path
    blueprint = Path("Smart_Traffic_Management_Blueprint.md").read_text(encoding="utf-8").lower()
    assert "oracle mae is less than or equal" not in blueprint
