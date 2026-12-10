"""Leakage-controlled traffic-arrival prediction and non-negative stacking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .scenarios import Scenario, expected_rate_matrix

FEATURE_COLUMNS = ("c30", "c60", "c120", "c300", "trend", "tot60", "t", "ph0", "ph1", "ph2", "ph3")
MODEL_NAMES = ("RF", "HGB", "Ridge")
PREDICTION_NAMES = (*MODEL_NAMES, "Averaging", "Stacking", "Persistence", "Oracle")


def _validate_arrivals(arrivals: np.ndarray) -> np.ndarray:
    array = np.asarray(arrivals)
    if array.shape != (8, config.HORIZON):
        raise ValueError(f"arrival input must have shape (8, {config.HORIZON})")
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError("arrival input must contain finite numeric values")
    if np.any(array < 0) or np.any(array != np.floor(array)):
        raise ValueError("arrival input must contain non-negative integer counts")
    return array.astype(np.int64, copy=False)


def _features_validated(values: np.ndarray, t: int, phase: int) -> dict[str, float]:
    if not isinstance(t, (int, np.integer)) or t < 0 or t > 1740 or t % config.PredConfig().sample_step:
        raise ValueError("t must be a sample point from 0 through 1740 in 5-second steps")
    if not 0 <= int(phase) < 4:
        raise ValueError("phase must be in 0..3")
    lane_a, lane_b = config.PHASE_LANES[int(phase)]

    def phase_window(width: int) -> int:
        start = max(0, t - width)
        return int(values[[lane_a, lane_b], start:t].sum())

    c30, c60, c120, c300 = (phase_window(width) for width in config.PredConfig().windows)
    start = max(0, t - 60)
    tot60 = int(values[:, start:t].sum())
    result = {
        "c30": float(c30), "c60": float(c60), "c120": float(c120), "c300": float(c300),
        "trend": float(c60 - (c120 - c60)), "tot60": float(tot60), "t": float(t),
    }
    result.update({f"ph{i}": float(i == int(phase)) for i in range(4)})
    if not np.isfinite(list(result.values())).all():
        raise ValueError("features must be finite")
    return result


def features_at(arrivals: np.ndarray, t: int, phase: int) -> dict[str, float]:
    """Build eleven features using only arrivals strictly before time `t`."""
    return _features_validated(_validate_arrivals(arrivals), t, phase)


def _target_validated(values: np.ndarray, t: int, phase: int) -> int:
    if not 0 <= t <= config.HORIZON - config.PredConfig().horizon:
        raise ValueError("target window must fit inside the episode horizon")
    if not 0 <= phase < 4:
        raise ValueError("phase must be in 0..3")
    lanes = config.PHASE_LANES[phase]
    return int(values[list(lanes), t:t + config.PredConfig().horizon].sum())


def target_at(arrivals: np.ndarray, t: int, phase: int) -> int:
    """Count phase-lane spawns in the future target window `[t, t+60)`."""
    return _target_validated(_validate_arrivals(arrivals), t, phase)


def build_dataset(items: list[tuple[Scenario, np.ndarray]]) -> pd.DataFrame:
    """Construct 349 time samples × four phases for each supplied scenario."""
    rows = []
    for scenario, raw_arrivals in items:
        arrivals = _validate_arrivals(raw_arrivals)
        for t in range(0, 1741, config.PredConfig().sample_step):
            for phase in range(4):
                features = _features_validated(arrivals, t, phase)
                rows.append({
                    **features,
                    "y": _target_validated(arrivals, t, phase),
                    "scenario_id": scenario.scenario_id,
                    "level": scenario.level,
                    "pattern": scenario.pattern,
                    "seed": scenario.seed,
                    "t": t,
                    "phase": phase,
                })
    return pd.DataFrame(rows)


def _new_base_models() -> dict[str, Any]:
    return {
        "RF": RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                    random_state=config.SKLEARN_RANDOM_STATE, n_jobs=-1),
        "HGB": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=6,
                                             random_state=config.SKLEARN_RANDOM_STATE),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    }


def train_ensemble(items: list[tuple[Scenario, np.ndarray]]) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fit base regressors and an OOF, scenario-grouped, non-negative stack."""
    if not items:
        raise ValueError("pred_train must contain at least one scenario")
    data = build_dataset(items)
    if data["scenario_id"].nunique() < config.PredConfig().group_splits:
        raise ValueError("GroupKFold stacking requires at least five pred_train scenarios")
    x = data.loc[:, FEATURE_COLUMNS].to_numpy(dtype=float)
    y = data["y"].to_numpy(dtype=float)
    groups = data["scenario_id"].to_numpy()
    oof = np.zeros((len(data), len(MODEL_NAMES)), dtype=float)
    fit_times: dict[str, float] = {}
    splitter = GroupKFold(n_splits=config.PredConfig().group_splits)
    for model_ix, name in enumerate(MODEL_NAMES):
        elapsed = 0.0
        for train_idx, hold_idx in splitter.split(x, y, groups):
            model = _new_base_models()[name]
            started = perf_counter()
            model.fit(x[train_idx], y[train_idx])
            elapsed += perf_counter() - started
            oof[hold_idx, model_ix] = np.maximum(model.predict(x[hold_idx]), 0.0)
        final_model = _new_base_models()[name]
        started = perf_counter()
        final_model.fit(x, y)
        elapsed += perf_counter() - started
        fit_times[name] = elapsed
        if model_ix == 0:
            models = {}
        models[name] = final_model

    stack = LinearRegression(positive=True)
    started = perf_counter()
    stack.fit(oof, y)
    fit_times["Stacking"] = perf_counter() - started
    bundle = {
        "models": models,
        "stack": stack,
        "model_names": MODEL_NAMES,
        "feature_columns": FEATURE_COLUMNS,
        "training_times_s": fit_times,
        "n_scenarios": int(data["scenario_id"].nunique()),
        "n_rows": int(len(data)),
    }
    return bundle, data


def _base_predictions(bundle: dict[str, Any], features: np.ndarray) -> dict[str, np.ndarray]:
    result = {name: np.maximum(np.asarray(bundle["models"][name].predict(features), dtype=float), 0.0)
              for name in MODEL_NAMES}
    if any(not np.isfinite(values).all() for values in result.values()):
        raise ValueError("a base model returned non-finite predictions")
    return result


def predict_from_features(bundle: dict[str, Any], feature_frame: pd.DataFrame | np.ndarray) -> dict[str, np.ndarray]:
    """Predict non-negative counts for every individual model and ensemble."""
    x = feature_frame.loc[:, FEATURE_COLUMNS].to_numpy(dtype=float) if isinstance(feature_frame, pd.DataFrame) else np.asarray(feature_frame, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(FEATURE_COLUMNS) or not np.isfinite(x).all():
        raise ValueError(f"prediction features must be a finite matrix with {len(FEATURE_COLUMNS)} columns")
    bases = _base_predictions(bundle, x)
    base_matrix = np.column_stack([bases[name] for name in MODEL_NAMES])
    stacked = np.maximum(np.asarray(bundle["stack"].predict(base_matrix), dtype=float), 0.0)
    averaging = np.mean(base_matrix, axis=1)
    if not np.isfinite(stacked).all():
        raise ValueError("stacked model returned non-finite predictions")
    return {**bases, "Averaging": averaging, "Stacking": stacked}


def expected_rate_targets(scenario: Scenario) -> np.ndarray:
    """Oracle reference from conditional Poisson rates, never realized arrivals."""
    rates = expected_rate_matrix(scenario)
    result = np.zeros((349, 4), dtype=float)
    for slot, t in enumerate(range(0, 1741, config.PredConfig().sample_step)):
        for phase, lanes in enumerate(config.PHASE_LANES):
            result[slot, phase] = rates[list(lanes), t:t + 60].sum()
    return result


@dataclass
class PredictionProvider:
    """Batch prediction cache provider shared by GP + Ensemble episodes."""

    bundle: dict[str, Any]

    def __post_init__(self) -> None:
        self._cache: dict[tuple[str, str, int], np.ndarray] = {}
        self.inference_times_s: list[float] = []

    def predict_scenario(self, scenario: Scenario, arrivals: np.ndarray) -> np.ndarray:
        values = _validate_arrivals(arrivals)
        key = (scenario.level, scenario.pattern, scenario.seed)
        if key in self._cache:
            return self._cache[key]
        feature_rows = []
        for t in range(0, 1741, config.PredConfig().sample_step):
            for phase in range(4):
                feature_rows.append(_features_validated(values, t, phase))
        started = perf_counter()
        outputs = predict_from_features(self.bundle, pd.DataFrame(feature_rows))
        self.inference_times_s.append(perf_counter() - started)
        result = outputs["Stacking"].reshape(349, 4)
        if result.shape != (349, 4) or not np.isfinite(result).all() or np.any(result < 0):
            raise RuntimeError("prediction provider produced an invalid cache")
        result.setflags(write=False)
        self._cache[key] = result
        return result


def _metric_values(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.size == 0 or predicted.shape != actual.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("metric inputs must be non-empty, finite, and paired")
    errors = predicted - actual
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    denominator = float(np.sum((actual - np.mean(actual)) ** 2))
    if denominator == 0:
        r2 = 1.0 if np.array_equal(actual, predicted) else 0.0
    else:
        r2 = float(1.0 - np.sum(errors ** 2) / denominator)
    return mae, rmse, r2


def _wilcoxon_safe(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    difference = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    if difference.size == 0 or not np.isfinite(difference).all():
        raise ValueError("Wilcoxon inputs must be non-empty and finite")
    if np.all(difference == 0):
        return 0.0, 1.0
    result = wilcoxon(left, right)
    return float(result.statistic), float(result.pvalue)


def evaluate_prediction_scenarios(
    bundle: dict[str, Any],
    scenarios: list[Scenario],
    results_dir: Path,
    split: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluate locked fitted models on validation or independent test scenarios."""
    if split not in ("val", "test"):
        raise ValueError("prediction evaluation split must be val or test")
    from .scenarios import generate_arrivals

    provider = PredictionProvider(bundle)
    rows = []
    expected_by_scenario: dict[str, np.ndarray] = {}
    for scenario in scenarios:
        arrivals = _validate_arrivals(generate_arrivals(scenario))
        prediction = provider.predict_scenario(scenario, arrivals)
        oracle = expected_rate_targets(scenario)
        expected_by_scenario[scenario.scenario_id] = prediction
        feature_rows = []
        target_values = []
        for t in range(0, 1741, config.PredConfig().sample_step):
            for phase in range(4):
                feature_rows.append(_features_validated(arrivals, t, phase))
                target_values.append(_target_validated(arrivals, t, phase))
        feature_frame = pd.DataFrame(feature_rows)
        predictions = predict_from_features(bundle, feature_frame)
        targets = np.asarray(target_values, dtype=float).reshape(349, 4)
        persistence = feature_frame["c60"].to_numpy(dtype=float).reshape(349, 4)
        for slot, t in enumerate(range(0, 1741, config.PredConfig().sample_step)):
            if t < config.PredConfig().eval_start:
                continue
            for phase in range(4):
                row = {
                    "scenario_id": scenario.scenario_id, "split": split, "level": scenario.level,
                    "pattern": scenario.pattern, "seed": scenario.seed, "t": t, "phase": phase,
                    "y_true": float(targets[slot, phase]), "Persistence": float(persistence[slot, phase]),
                    "Oracle": float(oracle[slot, phase]),
                }
                row.update({name: float(predictions[name][slot * 4 + phase])
                            for name in (*MODEL_NAMES, "Averaging", "Stacking")})
                rows.append(row)
    samples = pd.DataFrame(rows)
    samples = samples[samples["t"] >= config.PredConfig().eval_start].copy()
    validation_mae = bundle.get("validation_model_mae")
    if validation_mae is None:
        model_mae = {name: float(np.mean(np.abs(samples[name] - samples["y_true"]))) for name in MODEL_NAMES}
        best_individual = min(MODEL_NAMES, key=lambda name: (model_mae[name], name))
    else:
        best_individual = min(MODEL_NAMES, key=lambda name: (validation_mae[name], name))
    scenario_ids = list(samples["scenario_id"].drop_duplicates())
    scenario_mae = samples.groupby("scenario_id").apply(
        lambda group: pd.Series({name: float(np.mean(np.abs(group[name] - group["y_true"]))) for name in PREDICTION_NAMES}),
        include_groups=False,
    ).reindex(scenario_ids)
    stat, pvalue = (_wilcoxon_safe(scenario_mae["Stacking"].to_numpy(), scenario_mae[best_individual].to_numpy())
                    if split == "test" else (None, None))
    rows_metrics = []
    groups = [("overall", "all", samples)]
    groups.extend(("level", level, group) for level, group in samples.groupby("level", sort=True))
    groups.extend(("pattern", pattern, group) for pattern, group in samples.groupby("pattern", sort=True))
    for group_type, group_name, group in groups:
        best_error = float(np.mean(np.abs(group[best_individual] - group["y_true"])))
        stack_error = float(np.mean(np.abs(group["Stacking"] - group["y_true"])))
        reduction = 0.0 if best_error == 0 and stack_error == 0 else (None if best_error == 0 else 100.0 * (best_error - stack_error) / best_error)
        for model in PREDICTION_NAMES:
            mae, rmse, r2 = _metric_values(group["y_true"].to_numpy(), group[model].to_numpy())
            rows_metrics.append({
                "model": model, "split": split, "group_type": group_type, "group": group_name,
                "MAE": mae, "RMSE": rmse, "R2": r2, "n_rows": len(group),
                "selected_best_individual": best_individual,
                "error_reduction_vs_best_individual_pct": reduction if model == "Stacking" else None,
                "wilcoxon_statistic": stat if model == "Stacking" and group_type == "overall" else None,
                "wilcoxon_pvalue": pvalue if model == "Stacking" and group_type == "overall" else None,
            })
    metrics = pd.DataFrame(rows_metrics)
    if split == "test":
        results_dir.mkdir(parents=True, exist_ok=True)
        samples.to_csv(results_dir / "prediction_test_samples.csv", index=False)
        metrics.to_csv(results_dir / "prediction_metrics.csv", index=False)
    return metrics, samples, expected_by_scenario


def save_ensemble(bundle: dict[str, Any], results_dir: Path, inference_times: list[float] | None = None) -> None:
    """Persist fitted models and transparent stacking weights."""
    model_dir = results_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_dir / "ensemble.joblib")
    weights = {
        "base_models": list(MODEL_NAMES),
        "weights": [float(value) for value in bundle["stack"].coef_],
        "intercept": float(bundle["stack"].intercept_),
        "training_times_s": bundle["training_times_s"],
        "inference_time_per_scenario_s": float(np.mean(inference_times)) if inference_times else 0.0,
        "selected_best_individual": bundle.get("selected_best_individual"),
    }
    (results_dir / "stacking_weights.json").write_text(json.dumps(weights, indent=2, allow_nan=False), encoding="utf-8")


def load_ensemble(results_dir: Path) -> dict[str, Any]:
    """Load and validate a saved ensemble bundle."""
    path = results_dir / "models" / "ensemble.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"Ensemble model is missing: {path}")
    bundle = joblib.load(path)
    if tuple(bundle.get("model_names", ())) != MODEL_NAMES:
        raise ValueError("saved ensemble has an incompatible model set")
    return bundle


def train_and_evaluate(
    pred_train_items: list[tuple[Scenario, np.ndarray]],
    validation_scenarios: list[Scenario],
    test_scenarios: list[Scenario],
    results_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train only on pred_train, select the comparator on validation, then test once."""
    bundle, training_data = train_ensemble(pred_train_items)
    validation_metrics, _, _ = evaluate_prediction_scenarios(bundle, validation_scenarios, results_dir, "val")
    validation_overall = validation_metrics[validation_metrics["group_type"] == "overall"]
    model_mae = validation_overall.set_index("model")["MAE"].to_dict()
    selected = min(MODEL_NAMES, key=lambda name: (model_mae[name], name))
    bundle["validation_model_mae"] = {name: float(model_mae[name]) for name in MODEL_NAMES}
    bundle["selected_best_individual"] = selected
    test_metrics, test_samples, _ = evaluate_prediction_scenarios(bundle, test_scenarios, results_dir, "test")
    all_metrics = pd.concat([validation_metrics, test_metrics], ignore_index=True)
    all_metrics.to_csv(results_dir / "prediction_metrics.csv", index=False)
    provider = PredictionProvider(bundle)
    for scenario, arrivals in pred_train_items[:min(3, len(pred_train_items))]:
        provider.predict_scenario(scenario, arrivals)
    save_ensemble(bundle, results_dir, provider.inference_times_s)
    return bundle, all_metrics, test_samples, training_data
