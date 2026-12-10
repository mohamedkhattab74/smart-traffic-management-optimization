"""Independent test evaluation and reproducible report artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import os
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from . import config
from .controllers import FixedTimeController, GPController
from .gp import from_data, compile_tree
from .prediction import PredictionProvider, load_ensemble
from .scenarios import Scenario, generate_arrivals, make_scenarios, quick_scenarios, write_scenarios_csv
from .simulator import run_episode

COLORS = {"Baseline": "#9aa4b2", "GA": "#f5b942", "GP": "#35c9e8", "GP + Ensemble": "#a78bfa"}


def _markdown_table(frame: pd.DataFrame, floatfmt: str = ".3f") -> str:
    values = [[(format(v, floatfmt) if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v))
               for v in row] for row in frame.itertuples(index=False, name=None)]
    headers = list(map(str, frame.columns))
    widths = [max(len(headers[i]), *(len(row[i]) for row in values)) for i in range(len(headers))]
    line = lambda row: "| " + " | ".join(val.ljust(widths[i]) for i, val in enumerate(row)) + " |"
    return "\n".join([line(headers), line(["-" * w for w in widths]), *(line(row) for row in values)])


def _controller_artifacts(folder: Path, prefix: str):
    data = json.loads((folder / f"{prefix}_best.json").read_text(encoding="utf-8"))
    results = []
    for run in data["runs"]:
        if prefix == "ga":
            controller = FixedTimeController(tuple(run["plan_a"]), tuple(run["plan_b"]), name="GA")
        else:
            controller = GPController(from_data(run["tree"]), use_pred=prefix == "gp_ens",
                                      program=compile_tree(from_data(run["tree"])), name=prefix)
        results.append((int(run["seed"]), controller, data["champion_seed"] == run["seed"]))
    return results


def _paired_stats(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    champion = frame[frame["is_champion"] | (frame["controller"] == "Baseline")]
    metrics = ["avg_wait", "cost"]
    comparisons = [(group, "Baseline") for group in champion.loc[champion.controller != "Baseline", "controller"].unique()]
    if {"GP", "GP + Ensemble"}.issubset(set(champion.controller)):
        comparisons.append(("GP + Ensemble", "GP"))
    for group, reference in comparisons:
        subset = champion[(champion.controller == group) & champion.is_champion]
        reference_rows = champion[(champion.controller == reference)
                                  & (champion.is_champion | (champion.controller == "Baseline"))]
        for metric in metrics:
            reference_values = reference_rows.set_index("scenario_id")[metric]
            values = subset.set_index("scenario_id")[metric]
            joined = pd.concat([reference_values.rename("reference"), values.rename("method")], axis=1).dropna()
            delta = joined["reference"] - joined["method"]
            try:
                stat, p = wilcoxon(delta) if len(delta) and np.any(delta != 0) else (0.0, 1.0)
            except ValueError:
                stat, p = 0.0, 1.0
            rows.append({"controller": group, "reference": reference, "metric": metric, "n_pairs": len(joined),
                         "reference_mean": joined.reference.mean(), "method_mean": joined.method.mean(),
                         "mean_improvement": delta.mean(), "improved_fraction": float((delta > 0).mean()),
                         "wilcoxon_stat": stat, "wilcoxon_p": p})
    result = pd.DataFrame(rows)
    # Adjust the family of paired controller comparisons separately for each metric.
    # This includes the three baseline contrasts and the GP + Ensemble ablation.
    result["wilcoxon_p_holm"] = np.nan
    for _, indices in result.groupby("metric").groups.items():
        ordered = sorted(indices, key=lambda index: result.loc[index, "wilcoxon_p"])
        family_size = len(ordered)
        adjusted = 0.0
        for rank, index in enumerate(ordered):
            adjusted = max(adjusted, (family_size - rank) * float(result.loc[index, "wilcoxon_p"]))
            result.loc[index, "wilcoxon_p_holm"] = min(1.0, adjusted)
    return result


def _make_figures(frame: pd.DataFrame, out: Path, gp: dict | None = None, prediction: pd.DataFrame | None = None):
    out.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    metrics = ["avg_wait", "avg_queue", "max_queue", "throughput", "cost"]
    champion = frame[frame["is_champion"] | (frame["controller"] == "Baseline")]
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(9, 5))
        order = list(COLORS)
        vals = [champion.loc[champion.controller == c, metric].dropna() for c in order]
        ax.boxplot(vals, tick_labels=order, patch_artist=True,
                   boxprops={"facecolor": "#202b3a"}, medianprops={"color": "white"})
        for i, (c, arr) in enumerate(zip(order, vals)):
            if len(arr): ax.scatter(np.full(len(arr), i + 1), arr, s=15, alpha=.45, color=COLORS[c])
        ax.set_ylabel(metric.replace("_", " ").title()); ax.set_title(f"Test {metric.replace('_', ' ')} by controller")
        ax.grid(axis="y", alpha=.2); fig.tight_layout(); fig.savefig(out / f"test_{metric}.png", dpi=140); plt.close(fig)
    means = champion.groupby(["controller", "level"], as_index=False)[["avg_wait", "cost"]].mean()
    for metric in ("avg_wait", "cost"):
        fig, ax = plt.subplots(figsize=(9, 5))
        for c in COLORS:
            sub = means[means.controller == c]
            if not sub.empty: ax.plot(sub.level, sub[metric], marker="o", label=c, color=COLORS[c])
        ax.set_ylabel(metric.replace("_", " ").title()); ax.set_title(f"{metric.replace('_', ' ').title()} by demand level")
        ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out / f"load_{metric}.png", dpi=140); plt.close(fig)
    if gp:
        history_path = out.parent / f"gp_history_run{gp['champion_seed']}.csv"
        if history_path.exists():
            h = pd.read_csv(history_path); fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(h.generation, h.best_fitness, color=COLORS["GP"]); ax.set_title("GP training fitness by generation"); ax.set_xlabel("Generation"); ax.set_ylabel("Fitness"); fig.tight_layout(); fig.savefig(out / "gp_convergence.png", dpi=140); plt.close(fig)
        tree = gp.get("tree")
        if tree:
            leaf_ix = [0]; positions = {}
            def place(node, depth=0):
                if node[0] in ("term", "const"):
                    x = leaf_ix[0]; leaf_ix[0] += 1
                else:
                    children = [place(child, depth + 1) for child in node[1:]]
                    x = sum(child[0] for child in children) / len(children)
                y = -depth; positions[id(node)] = (x, y)
                return x, y
            place(tree); fig, ax = plt.subplots(figsize=(10, 5))
            def draw(node):
                x, y = positions[id(node)]
                label = str(node[1]) if node[0] in ("term", "const") else node[0]
                for child in node[1:] if node[0] not in ("term", "const") else []:
                    cx, cy = positions[id(child)]; ax.plot([x, cx], [y, cy], color="#64748b", zorder=1); draw(child)
                ax.text(x, y, label, ha="center", va="center", color="white", fontsize=9,
                        bbox={"boxstyle": "round,pad=.3", "facecolor": "#164e63" if node[0] not in ("term", "const") else "#334155", "edgecolor": "#35c9e8"})
            draw(tree); ax.set_title("Validation-selected GP rule tree"); ax.axis("off"); fig.tight_layout(); fig.savefig(out / "gp_tree.png", dpi=140); plt.close(fig)
    if prediction is not None and not prediction.empty:
        p = prediction[(prediction.group_type == "overall") & (prediction.split == "test")]
        if not p.empty:
            fig, ax = plt.subplots(figsize=(9, 5)); ax.bar(p.model, p.MAE, color="#a78bfa"); ax.set_ylabel("MAE (vehicles / 60 s)"); ax.set_title("Test prediction MAE"); ax.tick_params(axis="x", rotation=25); fig.tight_layout(); fig.savefig(out / "prediction_mae.png", dpi=140); plt.close(fig)
        by_level = prediction[(prediction.group_type == "level") & (prediction.split == "test")]
        if not by_level.empty:
            fig, ax = plt.subplots(figsize=(9, 5))
            for model in by_level.model.unique():
                sub = by_level[by_level.model == model]
                ax.plot(sub.group, sub.MAE, marker="o", label=model)
            ax.set_title("Prediction MAE by demand level"); ax.set_ylabel("MAE (vehicles / 60 s)"); ax.legend(); fig.tight_layout(); fig.savefig(out / "prediction_error_by_load.png", dpi=140); plt.close(fig)
    samples_path = out.parent / "prediction_test_samples.csv"
    if samples_path.exists():
        samples = pd.read_csv(samples_path)
        cols = [c for c in ("RF", "HGB", "Ridge", "Averaging", "Stacking") if c in samples]
        fig, ax = plt.subplots(figsize=(7, 7)); sample = samples.sample(min(2000, len(samples)), random_state=17)
        for col in cols: ax.scatter(sample.y_true, sample[col], s=5, alpha=.22, label=col)
        lim = max(float(sample.y_true.max()), max(float(sample[c].max()) for c in cols)); ax.plot([0, lim], [0, lim], color="white", linestyle="--"); ax.set_xlabel("Observed arrivals"); ax.set_ylabel("Predicted arrivals"); ax.set_title("Observed versus predicted phase arrivals"); ax.legend(markerscale=2); fig.tight_layout(); fig.savefig(out / "prediction_scatter.png", dpi=140); plt.close(fig)
        ts = samples[samples.scenario_id == samples.scenario_id.iloc[0]].sort_values("t").head(180)
        fig, ax = plt.subplots(figsize=(10, 4)); ax.plot(ts.t, ts.y_true, label="Observed", color="#f5b942"); ax.plot(ts.t, ts.Stacking, label="Stacking", color="#a78bfa"); ax.set_title("Observed and predicted demand over time"); ax.set_xlabel("Time (s)"); ax.set_ylabel("Arrivals in next 60 s"); ax.legend(); fig.tight_layout(); fig.savefig(out / "prediction_timeseries.png", dpi=140); plt.close(fig)
    weights_path = out.parent / "stacking_weights.json"
    if weights_path.exists():
        weights = json.loads(weights_path.read_text(encoding="utf-8")); names = weights.get("base_models", []); vals = weights.get("weights", [])
        if names and len(names) == len(vals):
            fig, ax = plt.subplots(figsize=(7, 4)); ax.barh(names, vals, color="#a78bfa"); ax.set_xlabel("Stacking weight"); ax.set_title("Validation-fitted stacking weights"); fig.tight_layout(); fig.savefig(out / "stacking_weights.png", dpi=140); plt.close(fig)
    ga_data_path = out.parent / "ga_best.json"
    if ga_data_path.exists():
        ga_data = json.loads(ga_data_path.read_text(encoding="utf-8")); ga_history = out.parent / f"ga_history_run{ga_data['champion_seed']}.csv"
        if ga_history.exists():
            h = pd.read_csv(ga_history); fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(h.generation, h.best_cost, color=COLORS["GA"], label="Best"); ax.plot(h.generation, h.mean_cost, color="#f9d888", label="Mean"); ax.set_xlabel("Generation"); ax.set_ylabel("Training cost"); ax.set_title("GA convergence"); ax.legend(); fig.tight_layout(); fig.savefig(out / "ga_convergence.png", dpi=140); plt.close(fig)
    # Representative shift traces also provide queue, phase, and per-vehicle wait views.
    trace_paths = list(out.parent.glob("trace_*.csv"))
    if trace_paths:
        trace = pd.read_csv(trace_paths[0]); qcols = [c for c in trace if c.startswith("queue_")]
        trace["total_queue"] = trace[qcols].sum(axis=1)
        fig, ax = plt.subplots(figsize=(10, 4)); ax.plot(trace.t, trace.total_queue, color="#35c9e8"); ax.set_xlabel("Time (s)"); ax.set_ylabel("Queued vehicles"); ax.set_title("Queue length during representative shift scenario"); fig.tight_layout(); fig.savefig(out / "queue_timeseries.png", dpi=140); plt.close(fig)
        fig, ax = plt.subplots(figsize=(10, 3)); ax.step(trace.t, trace.phase, where="post", color="#35c9e8"); clear = trace[trace.state == "CLEARANCE"]; ax.scatter(clear.t, clear.phase, s=3, color="#f5b942", label="Clearance"); ax.set_xlabel("Time (s)"); ax.set_ylabel("Signal phase"); ax.set_title("Signal phase and clearance timeline"); ax.legend(); fig.tight_layout(); fig.savefig(out / "phase_timeline.png", dpi=140); plt.close(fig)
        vehicle_waits = []
        for path in trace_paths:
            tdf = pd.read_csv(path)
            for cell in tdf.get("discharged_waits", []):
                try: vehicle_waits.extend(json.loads(cell))
                except (TypeError, json.JSONDecodeError): pass
        if vehicle_waits:
            fig, ax = plt.subplots(figsize=(9, 4)); ax.hist(vehicle_waits, bins=30, color="#35c9e8", alpha=.85); ax.set_xlabel("Wait (s)"); ax.set_ylabel("Vehicles"); ax.set_title("Per-vehicle wait distribution in representative traces"); fig.tight_layout(); fig.savefig(out / "vehicle_wait_histogram.png", dpi=140); plt.close(fig)
    # Paired champion improvements and measured compute cost.
    champion = frame[frame.is_champion | (frame.controller == "Baseline")]
    wide = champion.pivot(index="scenario_id", columns="controller", values="cost")
    if "Baseline" in wide:
        diffs = pd.DataFrame({c: wide["Baseline"] - wide[c] for c in COLORS if c != "Baseline" and c in wide})
        fig, ax = plt.subplots(figsize=(9, 4)); diffs.plot(kind="box", ax=ax, color="#a78bfa"); ax.axhline(0, color="white", linestyle="--"); ax.set_ylabel("Baseline cost − controller cost"); ax.set_title("Paired test cost improvements"); fig.tight_layout(); fig.savefig(out / "paired_cost_differences.png", dpi=140); plt.close(fig)
    cost_path = out.parent / "computational_cost.csv"
    if cost_path.exists():
        all_costs = pd.read_csv(cost_path)
        costs = all_costs[all_costs.phase == "test_eval"].groupby("controller", as_index=False).runtime_s.sum()
        fig, ax = plt.subplots(figsize=(9, 4)); ax.bar(costs.controller, costs.runtime_s, color=[COLORS.get(c, "#a78bfa") for c in costs.controller]); ax.set_ylabel("Measured test runtime (s)"); ax.set_title("Controller test computational cost"); fig.tight_layout(); fig.savefig(out / "computational_cost.png", dpi=140); plt.close(fig)
    unseen = champion.assign(test_group=np.where(champion.pattern == "heavy_left", "Unseen heavy-left", "In-distribution"))
    unseen_summary = unseen.groupby(["controller", "test_group"], as_index=False).cost.mean()
    if not unseen_summary.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        for c in COLORS:
            sub = unseen_summary[unseen_summary.controller == c]
            if len(sub): ax.plot(sub.test_group, sub.cost, marker="o", label=c, color=COLORS[c])
        ax.set_ylabel("Mean test cost"); ax.set_title("In-distribution versus unseen demand"); ax.legend(); fig.tight_layout(); fig.savefig(out / "in_vs_unseen.png", dpi=140); plt.close(fig)


def evaluate(results_dir: Path, quick: bool = False) -> pd.DataFrame:
    """Evaluate baseline and every stored evolutionary run on common test scenarios."""
    folder = results_dir
    scenarios = quick_scenarios("test") if quick else make_scenarios("test")
    write_scenarios_csv(folder, quick=quick, include_test=True)
    ga = _controller_artifacts(folder, "ga")
    gp = _controller_artifacts(folder, "gp")
    gpens = _controller_artifacts(folder, "gp_ens")
    provider = PredictionProvider(load_ensemble(folder))
    predmetrics = pd.read_csv(folder / "prediction_metrics.csv") if (folder / "prediction_metrics.csv").exists() else None
    rows: list[dict] = []
    traces: dict[str, pd.DataFrame] = {}
    count = len(scenarios)
    for i, scenario in enumerate(scenarios, 1):
        arrivals = generate_arrivals(scenario)
        controllers = [("Baseline", 0, FixedTimeController(), True)]
        controllers += [("GA", seed, ctl, champion) for seed, ctl, champion in ga]
        controllers += [("GP", seed, ctl, champion) for seed, ctl, champion in gp]
        controllers += [("GP + Ensemble", seed, ctl, champion) for seed, ctl, champion in gpens]
        for name, seed, controller, champion in controllers:
            pred = provider.predict_scenario(scenario, arrivals) if name == "GP + Ensemble" else None
            record = (scenario.pattern == "shift" and scenario.scenario_id.endswith("_0")
                      and (name == "Baseline" or champion))
            metrics, trace = run_episode(controller, arrivals, record_trace=record, prediction=pred)
            row = {"scenario_id": scenario.scenario_id, "level": scenario.level, "pattern": scenario.pattern,
                   "seed": scenario.seed, "controller": name, "run_seed": seed, "is_champion": champion, **metrics}
            rows.append(row)
            if trace is not None: traces[f"{name}_{scenario.level}".replace(" + ", "_").replace(" ", "_")] = pd.DataFrame(trace)
        print(f"Evaluated test scenario {i}/{count}: {scenario.scenario_id}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "test_episode_metrics.csv", index=False)
    dimensions = ["controller", "level", "pattern"]
    summary = frame.groupby(dimensions)[["avg_wait", "wait_p95", "avg_queue", "max_queue", "throughput", "avg_travel_time", "cost", "runtime_s"]].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(str(part) for part in col if part).rstrip("_") if isinstance(col, tuple) else str(col) for col in summary.columns]
    summary.to_csv(folder / "summary_by_controller_level_pattern.csv", index=False)
    per_run = frame.groupby(["controller", "run_seed", "is_champion", "level", "pattern"], as_index=False)[
        ["avg_wait", "avg_queue", "max_queue", "throughput", "avg_travel_time", "cost"]].mean()
    per_run.to_csv(folder / "summary_by_run.csv", index=False)
    stats = _paired_stats(frame)
    stats.to_csv(folder / "stat_tests.csv", index=False)
    _write_computational_cost(folder, frame)
    for key, trace in traces.items(): trace.to_csv(folder / f"trace_{key}.csv", index=False)
    _make_figures(frame, folder / "figures", json.loads((folder / "gp_best.json").read_text(encoding="utf-8")), predmetrics)
    report = ["# Generated test report", "", f"Mode: {'quick' if quick else 'full'}; scenarios: {len(scenarios)}.", "",
              "## Champion results", "", _markdown_table(champion_table(frame)), "",
              "## Paired tests", "", _markdown_table(stats, ".4g"), "",
              "All controller methods used the same seeded test scenarios. Each evolved method's three run-best candidates are reported; paired inference uses the validation-selected champion. GP + Ensemble is also paired directly against GP for the ablation comparison; `reference` identifies the comparison method. Holm-adjusted p-values correct the paired controller comparisons separately for each metric."]
    (folder / "report_tables.md").write_text("\n".join(report), encoding="utf-8")
    print(champion_table(frame).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return frame


def _write_computational_cost(folder: Path, frame: pd.DataFrame) -> pd.DataFrame:
    """Combine evolution, prediction, baseline, and test-runtime accounting."""
    columns = ["controller", "run_seed", "phase", "fitness_evaluation_calls",
               "unique_fitness_evaluations", "training_episodes", "validation_episodes",
               "test_episodes", "runtime_s"]
    rows: list[dict] = []
    baseline_path = folder / "baseline_train_val.csv"
    if baseline_path.exists():
        base = pd.read_csv(baseline_path)
        rows.append({"controller": "Baseline", "run_seed": 0, "phase": "train_val",
                     "training_episodes": int((base.split == "train").sum()),
                     "validation_episodes": int((base.split == "val").sum()),
                     "runtime_s": float(base.runtime_s.sum())})
    for prefix, label in (("ga", "GA"), ("gp", "GP"), ("gp_ens", "GP + Ensemble")):
        path = folder / f"{prefix}_best.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"controller": label, "run_seed": "ALL", "phase": "evolution_validation",
                     "fitness_evaluation_calls": int(payload.get("fitness_evaluation_calls", 0)),
                     "unique_fitness_evaluations": int(payload.get("unique_fitness_evaluations", 0)),
                     "training_episodes": int(payload.get("training_simulation_episodes", 0)),
                     "validation_episodes": int(payload.get("validation_simulation_episodes", 0)),
                     "runtime_s": float(payload.get("runtime_s", 0.0))})
    weights_path = folder / "stacking_weights.json"
    if weights_path.exists():
        weights = json.loads(weights_path.read_text(encoding="utf-8"))
        for model, runtime in weights.get("training_times_s", {}).items():
            rows.append({"controller": f"Predictor: {model}", "run_seed": 42,
                         "phase": "model_fit", "runtime_s": float(runtime)})
        rows.append({"controller": "Predictor: Stacking", "run_seed": 42,
                     "phase": "inference_per_scenario",
                     "runtime_s": float(weights.get("inference_time_per_scenario_s", 0.0))})
    test = frame.groupby(["controller", "run_seed"], as_index=False).agg(
        test_episodes=("scenario_id", "count"), runtime_s=("runtime_s", "sum"))
    for item in test.to_dict(orient="records"):
        rows.append({"controller": item["controller"], "run_seed": item["run_seed"],
                     "phase": "test_eval", "test_episodes": int(item["test_episodes"]),
                     "runtime_s": float(item["runtime_s"])})
    result = pd.DataFrame(rows, columns=columns)
    result.to_csv(folder / "computational_cost.csv", index=False)
    return result


def champion_table(frame: pd.DataFrame) -> pd.DataFrame:
    d = frame[frame.is_champion | (frame.controller == "Baseline")]
    return d.groupby("controller", as_index=False).agg(n=("scenario_id", "count"), avg_wait=("avg_wait", "mean"), avg_queue=("avg_queue", "mean"), throughput=("throughput", "mean"), cost=("cost", "mean"))
