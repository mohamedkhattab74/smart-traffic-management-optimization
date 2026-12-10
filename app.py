"""Streamlit dashboard for Smart Traffic Management experiments."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from traffic.config import LEVEL_FLOW
from traffic.controllers import FixedTimeController, GPController
from traffic.evaluation import COLORS
from traffic.gp import compile_tree, from_data
from traffic.prediction import PredictionProvider, load_ensemble
from traffic.scenarios import Scenario, generate_arrivals, make_scenarios
from traffic.simulator import run_episode
from traffic.viz import trace_svg

ROOT = Path(__file__).resolve().parent
_full_results = ROOT / "results-full"
def _full_evaluation_complete(path: Path) -> bool:
    manifest_path = path / "run_manifest.json"
    metrics_path = path / "test_episode_metrics.csv"
    if not (manifest_path.is_file() and metrics_path.is_file()):
        return False
    try:
        stage_map = json.loads(manifest_path.read_text(encoding="utf-8")).get("stages", {})
        return any(stage.get("mode") == "full" for stage in stage_map.values() if isinstance(stage, dict))
    except (OSError, json.JSONDecodeError):
        return False

_default_results = _full_results if _full_evaluation_complete(_full_results) else ROOT / "results"
RESULTS = Path(os.environ.get("TRAFFIC_RESULTS_DIR", _default_results))
COMMAND = "python run_experiments.py --stage all --quick --results-dir results"
st.set_page_config(page_title="Smart Traffic Management", page_icon="🚦", layout="wide")


@st.cache_data
def _read_csv(path: str) -> pd.DataFrame | None:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


def _missing():
    st.info(f"Experiment results are not available yet. Run `{COMMAND}` from the project folder.", title="No results found")


def _result(name: str):
    frame = _read_csv(str(RESULTS / name))
    if frame is None:
        _missing()
    return frame


def _evolved(prefix: str):
    path = RESULTS / f"{prefix}_best.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _controller(name: str):
    if name == "Baseline":
        return FixedTimeController()
    prefix = {"GA": "ga", "GP": "gp", "GP + Ensemble": "gp_ens"}[name]
    data = _evolved(prefix)
    if data is None:
        return None
    if prefix == "ga":
        return FixedTimeController(tuple(data["plan_a"]), tuple(data["plan_b"]), name="GA")
    tree = from_data(data["tree"])
    return GPController(tree, use_pred=prefix == "gp_ens", program=compile_tree(tree), name=name)


@st.fragment(run_every="300ms")
def _replay(trace: list[dict], speed: int, metrics: dict):
    n = len(trace)
    if st.session_state.get("live_playing", False):
        st.session_state["live_frame"] = (int(st.session_state.get("live_frame", 0)) + speed) % n
    frame = st.slider("Simulation second", 0, n-1, min(n-1, int(st.session_state.get("live_frame", 0))), key="live_frame")
    st.html(trace_svg(trace[frame]))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average wait", f"{metrics['avg_wait']:.1f} s")
    c2.metric("Average queue", f"{metrics['avg_queue']:.1f}")
    c3.metric("Throughput", f"{metrics['throughput']:.0f} vehicles")
    c4.metric("Cost", f"{metrics['cost']:.3f}")


st.title("Smart traffic management")
st.caption("Deterministic intersection simulation · GA, GP, and traffic forecasting")
manifest_file = RESULTS / "run_manifest.json"
run_mode = None
if manifest_file.exists():
    try:
        run_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        stages = run_manifest.get("stages", {})
        run_mode = stages.get("all", {}).get("mode") or next((item.get("mode") for item in reversed(list(stages.values())) if isinstance(item, dict) and item.get("mode")), None)
    except (OSError, json.JSONDecodeError):
        run_mode = None
if run_mode == "quick":
    st.warning("Quick smoke-run results are shown. They are not final research results; run the full experiment before drawing conclusions.", title="Quick results")
elif run_mode == "full":
    st.success("Full evaluation results are loaded from the selected results folder.", icon=":material/verified:")
else:
    st.info("Result mode is not verified yet. Run the full experiment before treating any metrics as final.", title="Check evaluation status")
tabs = st.tabs(["Live simulation", "Controller comparison", "Prediction models", "GA evolution", "GP rule", "Experiment setup"])

with tabs[0]:
    st.header("Live simulation")
    scenarios = make_scenarios("test")
    labels = [f"{s.level.title()} · {s.pattern.replace('_', ' ').title()} · {s.scenario_id}" for s in scenarios]
    col1, col2, col3 = st.columns(3)
    with col1: selected = st.selectbox("Test scenario", range(len(scenarios)), format_func=lambda i: labels[i], key="live_scenario")
    with col2: controller_name = st.selectbox("Controller", ["Baseline", "GA", "GP", "GP + Ensemble"], key="live_controller")
    with col3: speed = st.selectbox("Playback speed", [1, 2, 5, 10], format_func=lambda x: f"{x}×", key="live_speed")
    custom_seed = st.number_input("Custom scenario seed (outside the test set)", min_value=1, max_value=2**31-1, value=81231, step=1)
    use_custom = st.checkbox("Use custom seed")
    if st.button("Run simulation", type="primary", key="run_live"):
        scenario = scenarios[selected]
        if use_custom:
            scenario = Scenario("custom", scenario.level, scenario.pattern, int(custom_seed), f"custom_{scenario.level}_{scenario.pattern}_{custom_seed}")
        controller = _controller(controller_name)
        if controller is None:
            _missing()
        else:
            arrivals = generate_arrivals(scenario)
            pred = None
            if controller_name == "GP + Ensemble":
                model = load_ensemble(RESULTS)
                pred = PredictionProvider(model).predict_scenario(scenario, arrivals)
            metrics, trace = run_episode(controller, arrivals, record_trace=True, prediction=pred)
            st.session_state["live_trace"] = trace
            st.session_state["live_metrics"] = metrics
    if st.button("Compare all controllers on this scenario", key="compare_live"):
        scenario = scenarios[selected]
        if use_custom:
            scenario = Scenario("custom", scenario.level, scenario.pattern, int(custom_seed), f"custom_{scenario.level}_{scenario.pattern}_{custom_seed}")
        arrivals = generate_arrivals(scenario)
        compare_rows = []
        for name in ("Baseline", "GA", "GP", "GP + Ensemble"):
            candidate = _controller(name)
            if candidate is None:
                _missing()
                compare_rows = []
                break
            forecast = None
            if name == "GP + Ensemble": forecast = PredictionProvider(load_ensemble(RESULTS)).predict_scenario(scenario, arrivals)
            result, _ = run_episode(candidate, arrivals, prediction=forecast)
            compare_rows.append({"Controller": name, "Average wait (s)": result["avg_wait"], "Average queue": result["avg_queue"], "Throughput": result["throughput"], "Cost": result["cost"]})
        if compare_rows:
            st.dataframe(pd.DataFrame(compare_rows), hide_index=True, alt="Side by side results from running all four controllers on the same scenario")
    trace = st.session_state.get("live_trace")
    if trace:
        play_label = "Pause replay" if st.session_state.get("live_playing", False) else "Play replay"
        if st.button(play_label, key="toggle_replay"):
            st.session_state["live_playing"] = not st.session_state.get("live_playing", False)
        _replay(trace, int(speed), st.session_state["live_metrics"])
    else:
        st.caption("Run a deterministic episode to inspect its signal phases and queues.")

with tabs[1]:
    st.header("Controller comparison")
    frame = _result("test_episode_metrics.csv")
    if frame is not None:
        view = frame[frame.is_champion | (frame.controller == "Baseline")]
        with st.container(horizontal=True):
            level = st.selectbox("Demand level", ["All", "low", "medium", "high"], key="cmp_level")
            pattern = st.selectbox("Arrival pattern", ["All", "constant", "shift", "surge", "heavy_left"], key="cmp_pattern")
        if level != "All": view = view[view.level == level]
        if pattern != "All": view = view[view.pattern == pattern]
        summary = view.groupby("controller", as_index=False).agg(avg_wait=("avg_wait", "mean"), avg_queue=("avg_queue", "mean"), cost=("cost", "mean"), throughput=("throughput", "mean"))
        st.dataframe(summary, hide_index=True, alt="Filtered controller test performance comparison")
        st.bar_chart(summary, x="controller", y="avg_wait", color="controller", alt="Average test wait by controller; lower is better")
        st.bar_chart(summary, x="controller", y="cost", color="controller", alt="Normalized test cost by controller; lower is better")
        stat = _result("stat_tests.csv")
        if stat is not None: st.dataframe(stat, hide_index=True, alt="Paired Wilcoxon test results comparing champion controllers with baseline")

with tabs[2]:
    st.header("Prediction models")
    prediction = _result("prediction_metrics.csv")
    if prediction is not None:
        pred = prediction[(prediction.group_type == "overall") & prediction.split.isin(["val", "test"])]
        st.dataframe(pred, hide_index=True, alt="Validation and test MAE, RMSE, and R squared for each prediction model")
        st.bar_chart(pred[pred.split == "test"], x="model", y="MAE", color="model", alt="Test MAE by predictor, lower is better")
        weights = RESULTS / "stacking_weights.json"
        if weights.exists(): st.json(json.loads(weights.read_text(encoding="utf-8")))
        samples = _result("prediction_test_samples.csv")
        if samples is not None: st.caption(f"Test predictions: {len(samples):,} phase-window observations.")

with tabs[3]:
    st.header("GA evolution")
    data = _evolved("ga")
    history_path = RESULTS / f"ga_history_run{data['champion_seed']}.csv" if data else None
    hist = _read_csv(str(history_path)) if history_path and history_path.exists() else None
    if data is None or hist is None: _missing()
    else:
        st.metric("Validation champion", f"Seed {data['champion_seed']} · {data['validation_cost']:.3f}")
        st.line_chart(hist, x="generation", y=["best_cost", "mean_cost"], alt="GA best and mean training cost across generations")
        st.json({"plan_a": data["plan_a"], "plan_b": data["plan_b"], "cycle_a": data["cycle_a"], "cycle_b": data["cycle_b"]})

with tabs[4]:
    st.header("GP rule")
    gp = _evolved("gp")
    gpens = _evolved("gp_ens")
    if gp is None or gpens is None: _missing()
    else:
        mode = st.segmented_control("Rule", ["GP", "GP + Ensemble"], default="GP", key="gp_mode")
        chosen = gp if mode == "GP" else gpens
        st.code(chosen["simplified"])
        st.caption(f"Validation cost {chosen['validation_cost']:.3f} · {chosen['nodes']} nodes · depth {chosen['depth']}")
        st.dataframe(pd.DataFrame(chosen["decision_trace"]), hide_index=True, alt="Sample validation decision scores and chosen green phase")
        trees = [p for p in ("gp", "gp_ens") if (RESULTS / f"{p}_best.json").exists()]
        hist_names = [f"{p}_history_run{_evolved(p)['champion_seed']}.csv" for p in trees]
        hist_frames = [(_read_csv(str(RESULTS / n))) for n in hist_names]
        available = [h.assign(method=n.split("_")[0]) for h, n in zip(hist_frames, hist_names) if h is not None]
        if available: st.line_chart(pd.concat(available, ignore_index=True), x="generation", y="best_fitness", color="method", alt="Best GP training fitness by generation")

with tabs[5]:
    st.header("Experiment setup")
    manifest_path = RESULTS / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        st.json({"python": manifest.get("python"), "platform": manifest.get("platform"), "packages": manifest.get("packages"), "stages": manifest.get("stages")})
        scenarios_frame = _result("scenarios.csv")
        if scenarios_frame is not None:
            st.dataframe(scenarios_frame, hide_index=True, alt="Scenario metadata, including demand level, arrival pattern, and random seed")
    else: _missing()
    st.code("python -m venv .venv\n.venv\\Scripts\\python -m pip install -r requirements.txt\n.venv\\Scripts\\python run_experiments.py --stage all --quick --results-dir results\n.venv\\Scripts\\streamlit run app.py", language="powershell")
