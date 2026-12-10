"""Command-line entry point for the reproducible traffic experiments."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd

from traffic.config import config_dict
from traffic.controllers import FixedTimeController
from traffic.ga import run_ga
from traffic.gp import run_gp
from traffic.prediction import PredictionProvider, load_ensemble, train_and_evaluate
from traffic.evaluation import evaluate
from traffic.scenarios import generate_arrivals, make_scenarios, quick_scenarios, write_scenarios_csv
from traffic.simulator import run_episode

ROOT = Path(__file__).resolve().parent


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_baseline(results_dir: Path, quick: bool = False) -> pd.DataFrame:
    """Evaluate the fixed-time baseline on training and validation only."""
    results_dir.mkdir(parents=True, exist_ok=True)
    write_scenarios_csv(results_dir, quick=quick, include_test=False)
    rows = []
    for split in ("train", "val"):
        scenarios = quick_scenarios(split) if quick else make_scenarios(split)
        for scenario in scenarios:
            metrics, _ = run_episode(FixedTimeController(), generate_arrivals(scenario))
            rows.append({"split": split, "scenario_id": scenario.scenario_id, "level": scenario.level,
                         "pattern": scenario.pattern, "seed": scenario.seed, **metrics})
    frame = pd.DataFrame(rows)
    frame.to_csv(results_dir / "baseline_train_val.csv", index=False)
    summary = frame.groupby(["split", "level"], as_index=False)[["avg_wait", "avg_queue", "throughput", "cost"]].mean()
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return frame


def _load_manifest(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    packages = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "plotly", "streamlit", "joblib", "pytest"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "not-installed"
    return {"python": sys.version, "platform": platform.platform(), "packages": packages,
            "config": config_dict(), "stages": {}}


def _scenario_items(set_name: str, quick: bool):
    scenarios = quick_scenarios(set_name) if quick else make_scenarios(set_name)
    return [(scenario, generate_arrivals(scenario)) for scenario in scenarios]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("baseline", "ga", "gp", "predict", "gp_ens", "evaluate", "all"), default="baseline")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    results_dir = args.results_dir.resolve()
    manifest_path = results_dir / "run_manifest.json"
    manifest = _load_manifest(manifest_path)
    manifest["config"] = config_dict()
    stage = {"started_at": _utc_now()}
    started = perf_counter()
    if args.stage == "all":
        # Training stages remain explicit and reproducible; `all` runs in dependency order.
        run_baseline(results_dir, quick=args.quick)
        train = _scenario_items("train", args.quick); validation = _scenario_items("val", args.quick)
        run_ga(train, validation, results_dir, quick=args.quick, workers=args.workers)
        gp_train = [(s, a, None) for s, a in train]; gp_validation = [(s, a, None) for s, a in validation]
        run_gp(gp_train, gp_validation, results_dir, quick=args.quick, workers=args.workers)
        pred_train = _scenario_items("pred_train", args.quick)
        pred_val = quick_scenarios("val") if args.quick else make_scenarios("val")
        pred_test = quick_scenarios("test") if args.quick else make_scenarios("test")
        bundle, _, _, _ = train_and_evaluate(pred_train, pred_val, pred_test, results_dir)
        provider = PredictionProvider(bundle)
        ptrain = [(s, a, provider.predict_scenario(s, a)) for s, a in train]
        pval = [(s, (a := generate_arrivals(s)), provider.predict_scenario(s, a)) for s in pred_val]
        run_gp(ptrain, pval, results_dir, quick=args.quick, workers=args.workers, use_pred=True)
        evaluate(results_dir, quick=args.quick)
    elif args.stage == "baseline":
        run_baseline(results_dir, quick=args.quick)
    elif args.stage == "ga":
        train = _scenario_items("train", args.quick)
        validation = _scenario_items("val", args.quick)
        champion, runs = run_ga(train, validation, results_dir, quick=args.quick, workers=args.workers)
        print(f"GA champion seed={champion.seed} train_cost={champion.train_cost:.4f} "
              f"validation_cost={champion.validation_cost:.4f} runs={len(runs)}")
    elif args.stage == "gp":
        train = [(scenario, arrivals, None) for scenario, arrivals in _scenario_items("train", args.quick)]
        validation = [(scenario, arrivals, None) for scenario, arrivals in _scenario_items("val", args.quick)]
        champion, runs = run_gp(train, validation, results_dir, quick=args.quick, workers=args.workers)
        print(f"GP champion seed={champion.seed} train_cost={champion.train_cost:.4f} "
              f"validation_cost={champion.validation_cost:.4f} runs={len(runs)}")
        print(f"Rule: {champion.explanation['expression']}")
        print(f"Explanation: {champion.explanation['simplified_expression']}; terminals={champion.explanation['terminals']}; "
              f"nodes={champion.nodes}; depth={champion.depth}")
        print(pd.DataFrame(champion.explanation["decision_trace"]).to_string(index=False))
    elif args.stage == "predict":
        pred_train = _scenario_items("pred_train", args.quick)
        validation = quick_scenarios("val") if args.quick else make_scenarios("val")
        tests = quick_scenarios("test") if args.quick else make_scenarios("test")
        bundle, prediction_metrics, _, training_data = train_and_evaluate(pred_train, validation, tests, results_dir)
        print(f"Ensemble fitted on {training_data['scenario_id'].nunique()} pred_train scenarios "
              f"({len(training_data)} samples). Best individual by validation MAE: {bundle['selected_best_individual']}.")
        print(prediction_metrics[(prediction_metrics["group_type"] == "overall") &
                                 (prediction_metrics["split"].isin(["val", "test"]))]
              [["model", "split", "MAE", "RMSE", "R2"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    elif args.stage == "gp_ens":
        bundle = load_ensemble(results_dir)
        provider = PredictionProvider(bundle)
        gp_train = []
        gp_validation = []
        for scenario, arrivals in _scenario_items("train", args.quick):
            gp_train.append((scenario, arrivals, provider.predict_scenario(scenario, arrivals)))
        validation_scenarios = quick_scenarios("val") if args.quick else make_scenarios("val")
        for scenario in validation_scenarios:
            arrivals = generate_arrivals(scenario)
            gp_validation.append((scenario, arrivals, provider.predict_scenario(scenario, arrivals)))
        champion, runs = run_gp(gp_train, gp_validation, results_dir, quick=args.quick,
                                workers=args.workers, use_pred=True)
        print(f"GP + Ensemble champion seed={champion.seed} train_cost={champion.train_cost:.4f} "
              f"validation_cost={champion.validation_cost:.4f} runs={len(runs)}")
        print(f"Rule: {champion.explanation['expression']}; prediction cache built for "
              f"{len(provider.inference_times_s)} train/validation scenarios.")
    elif args.stage == "evaluate":
        evaluate(results_dir, quick=args.quick)
    stage["ended_at"] = _utc_now()
    stage["elapsed_s"] = perf_counter() - started
    stage["mode"] = "quick" if args.quick else "full"
    manifest.setdefault("stages", {})[args.stage] = stage
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
