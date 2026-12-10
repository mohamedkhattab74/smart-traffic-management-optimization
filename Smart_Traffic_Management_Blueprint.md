# Smart Traffic Management — Implementation Blueprint

**Project C: Intelligent Traffic Management and Traffic Light Optimization**
Techniques: Genetic Algorithm (GA) · Genetic Programming (GP) · Ensemble Learning
Target: Python 3.11+, Windows-friendly, fully local, fully reproducible

> **How to use this document.** This blueprint is the single source of truth for the implementation. It is written to be handed to OpenAI Codex (or any coding agent) and implemented batch by batch. All architectural decisions are already made. Where this document says "MUST", it is a hard requirement. Where the official course document is unclear, the ambiguity is listed explicitly in Section 1.3 instead of being silently resolved.

---

## Table of Contents

1. Requirement Analysis and Traceability
2. Engineering Decisions and Justification
3. System Architecture and Data Flow
4. Traffic Simulation Specification
5. Baseline and Controller Interface
6. Genetic Algorithm Specification
7. Genetic Programming Specification
8. Ensemble Learning Specification
9. Experimental Design
10. Streamlit Dashboard Specification
11. Project Structure
12. Implementation Batches
13. Instructions for Codex
14. Final Deliverables
15. References
16. Appendix A: Master Configuration Table
17. Appendix B: Calibration Sanity Check

---

## 1. Requirement Analysis and Traceability

### 1.1 Source of truth

The official document `Project ML.docx` ("Individual Project: Genetic Algorithms, Genetic Programming and Ensemble Learning in Practice") is the source of truth. Project C asks for five parts. The general requirements apply to all projects. Everything below was extracted from that document.

### 1.2 Traceability matrix

Every official requirement maps to a design section, a source file, and a produced artifact. Codex MUST keep this matrix true. The final README must contain it.

| # | Official requirement (Project C / General) | Blueprint section | Source file(s) | Artifact / evidence |
|---|---|---|---|---|
| C1.1 | Select a traffic dataset or simulation and justify it | 2.1, 2.2 | `docs/DESIGN_DECISIONS.md` | Justification text |
| C1.2 | Define road layout, intersections, movements, traffic conditions | 4.1, 4.2, 4.5 | `traffic/simulator.py`, `traffic/scenarios.py` | `results/scenarios.csv`, intersection figure |
| C1.3 | Baseline traffic-control strategy (fixed schedule and/or baseline prediction) | 5.1, 8.7 | `traffic/controllers.py`, `traffic/prediction.py` | `FixedTimeController`, persistence predictor |
| C1.4 | Fixed set of scenarios, same test cases for all methods | 9.1, 9.4 | `traffic/scenarios.py` | `results/scenarios.csv` (fixed seeds) |
| C2.1 | GA optimises phase durations / cycle length | 6.1 | `traffic/ga.py` | `results/ga_best.json` |
| C2.2 | GA chromosome representation | 6.2 | `traffic/ga.py` | Documented in code and report |
| C2.3 | GA fitness reducing congestion, metrics justified | 4.8, 6.4 | `traffic/simulator.py`, `traffic/ga.py` | Cost function in docs |
| C2.4 | GA selection, crossover, mutation, justified | 6.5 | `traffic/ga.py` | `docs/DESIGN_DECISIONS.md` |
| C2.5 | Report evaluations and computational cost | 6.7, 9.7 | `traffic/ga.py`, `traffic/evaluation.py` | `results/computational_cost.csv` |
| C3.1 | GP evolves adaptive control rules | 7.1 | `traffic/gp.py` | `results/gp_best.json` |
| C3.2 | Traffic info available to rules | 7.3 | `traffic/controllers.py` | Terminal table |
| C3.3 | Terminals and at least five functions | 7.3, 7.4 | `traffic/gp.py` | Seven functions defined |
| C3.4 | Fitness rewards flow, penalises waiting, congestion, unsafe behaviour | 7.7 | `traffic/gp.py`, `traffic/simulator.py` | Fitness formula |
| C3.5 | Test evolved rules on unseen conditions | 9.1, 9.5 | `run_experiments.py` | Test-set results incl. unseen pattern |
| C3.6 | Print evolved program readably and explain it | 7.10 | `traffic/gp.py`, `app.py` | `results/gp_best.json`, dashboard panel |
| C4.1 | Multiple prediction models | 8.4 | `traffic/prediction.py` | RF, HistGB, Ridge |
| C4.2 | Combine with voting or stacking, strategy matches task | 8.5 | `traffic/prediction.py` | Stacking (primary), averaging (ablation) |
| C4.3 | Evaluate ensemble vs individual models | 8.6 | `traffic/prediction.py` | `results/prediction_metrics.csv` |
| C4.4 | Explain how predictions support decisions; compare integrated controller | 8.8 | `traffic/controllers.py`, `traffic/gp.py` | GP+Ensemble controller in comparison |
| C5.1 | Compare baseline, GA, GP on same scenarios; ensemble vs individual models on same periods | 9.4 | `run_experiments.py` | `results/test_episode_metrics.csv` |
| C5.2 | Traffic metrics (wait, queue, throughput, travel time) | 4.7 | `traffic/simulator.py` | Metric columns |
| C5.3 | Prediction metrics (MAE, RMSE) | 8.6 | `traffic/prediction.py` | `prediction_metrics.csv` |
| C5.4 | Simulation evaluations and running time | 9.7 | `traffic/evaluation.py` | `computational_cost.csv` |
| C5.5 | Plots comparing methods under different loads | 9.8 | `traffic/evaluation.py` | `results/figures/*.png` |
| G1 | Baseline | 5.1 | `traffic/controllers.py` | Included in all comparisons |
| G2 | GA: chromosome, fitness, selection, crossover, mutation | 6 | `traffic/ga.py` | All defined |
| G3 | GP: terminals, functions, fitness, size constraints | 7 | `traffic/gp.py` | Max depth 6, max nodes 35 |
| G4 | Ensemble: at least two models, justified strategy, evaluated vs components | 8 | `traffic/prediction.py` | Three models + stacking |
| G5 | Fair comparison, same test cases, state all settings | 9.4 | `run_experiments.py`, `traffic/config.py` | `run_manifest.json` |
| G6 | Reproducibility, fixed seeds, documented parameters | 9.2, 9.9 | whole project | Seeds in config, manifest, determinism test |
| G7 | Independent test | 9.1 | `traffic/scenarios.py` | Disjoint seeds; test data used only for final prediction evaluation and controller evaluation, never for fitting, evolution, tuning, or selection |
| G8 | Research and citation | 15 | `README.md`, report | Reference list |
| G9 | Individual work: the student writes and submits their own implementation, experiments, analysis, and report; any AI assistance must follow the instructor's policy | 1.3 (U12), 13 | all submitted work | Student authorship and instructor-policy confirmation |
| Sub | Source code, documentation, project discussion | 14 | all | Deliverables list |

### 1.3 Ambiguities in the official document (explicitly identified)

The official document leaves the following project choices unspecified or ambiguous. The decisions or required clarifications here are **project decisions**, not official requirements. The report MUST say so.

| # | Unclear or unspecified in the official document | Decision taken in this blueprint |
|---|---|---|
| U1 | Dataset vs simulator: "dataset **or** simulation environment". | A custom lightweight simulator (Section 2.2). |
| U2 | Number of scenarios, episodes, generations, population sizes. | Fixed in Section 9 and Appendix A. |
| U3 | Definition of "unsafe signal behavior". | Defined in 4.4 and 7.7: premature switch requests and starvation. Clearance, minimum green, and maximum green are hard simulator constraints. `MAX_RED` is a GP service-request threshold subordinate to the environment's hard maximum-green cyclic override, not an independent deadline. |
| U4 | Whether the ensemble must be integrated into control ("**If** you integrate…"). | It is integrated (GP + Ensemble controller), and also evaluated separately as a predictor. |
| U5 | Baseline "fixed signal schedule, **or** baseline prediction approach". | Both are implemented: fixed-time controller and persistence predictor. |
| U6 | Report format, length, structure; format of the discussion. | Structure proposed in 14.3. |
| U7 | Citation style. | Numeric IEEE-style list (Section 15). |
| U8 | Any target performance (e.g. "must beat baseline"). | None assumed. Results are reported honestly even if a method does not beat the baseline. |
| U9 | Whether GA/GP must be hand-written or may use a library. | Hand-written GA and GP (no evolutionary library), to be explainable in the discussion. |
| U10 | Compute-time limit. | Target: full pipeline under about 90 minutes on a 4-core Windows PC (Section 9.7). |
| U11 | Topic-selection deadline (Week 1), submission date. | Administrative, outside the technical scope. |
| U12 | Whether AI coding assistance is permitted under the individual-work requirement. | The official document says the student must write and submit their own implementation, experiments, analysis, and report, but does not state whether AI assistance is allowed. Confirm the instructor's policy before using generated work in the submission; this blueprint does not override that requirement. |

---

## 2. Engineering Decisions and Justification

### 2.1 Decision summary

| Topic | Decision |
|---|---|
| Language | Python 3.11+ |
| Simulator | **Custom queue-based discrete-time intersection simulator** (1 s time step). SUMO is documented as the rejected alternative and as future work. |
| Network | **One 4-way signalised intersection**, 8 lanes (through and left lane per approach), 4 protected phases. |
| Traffic data | Synthetic, seeded Poisson arrivals with time-varying demand patterns. No external dataset. |
| GA | Hand-written real-coded GA, 10 genes (two time-of-day signal plans). |
| GP | Hand-written tree GP evolving a **phase-priority function** `score(phase)` from traffic terminals. |
| Ensemble | Random Forest + Histogram Gradient Boosting + Ridge, combined by **stacking** (non-negative linear meta-learner). Predicts arrivals in the next 60 s per phase. |
| Ensemble integration | Predictions are a GP terminal `PA`. A separate GP run with `PA` gives the "GP + Ensemble" controller. |
| Dashboard | Streamlit, dark theme, inline-SVG intersection animation, Plotly charts. |
| Libraries | numpy, pandas, scipy, scikit-learn, matplotlib, plotly, streamlit, joblib, pytest. |

### 2.2 Why a custom simulator instead of SUMO

SUMO is the standard open-source traffic simulator and was evaluated first.

1. **Experiment volume.** GA and GP need tens of thousands of simulated episodes. Under the full-mode settings, the uncached upper bound is about 220,164 simulation episodes across evolution, validation, baseline calibration, and final test evaluation (the exact derivation is in Section 9.7). Caching can reduce the evolutionary episode count. An in-process Python loop is expected to take milliseconds per episode. SUMO controlled through TraCI is a separate process and communicates through a socket at every step, which is typically far slower per episode. Its in-process variant (libsumo) reduces this but adds more installation and version coupling.
2. **Windows installation and reproducibility.** SUMO needs a separate binary installation, the `SUMO_HOME` environment variable, and matching Python bindings. A pure-Python simulator is installed by `pip install -r requirements.txt` only and is bit-for-bit reproducible with seeded generators.
3. **Common random numbers.** With pre-generated arrival arrays, every controller sees exactly the same vehicles. This gives the fairest possible comparison and lowers variance.
4. **Explainability.** The whole simulator is a few hundred lines. The student can explain every line during the discussion.
5. **Sufficient realism for the required techniques.** The simulator models vehicles, per-lane FIFO queues, stop-line discharge at saturation flow, start-up lost time, yellow and all-red clearance, signal phases, minimum and maximum green, and free-flow travel time.

**Stated limitation (MUST appear in the report).** The simulator is a queue-based (mesoscopic) model. It has no car-following, lane changing, pedestrians, or turning conflicts, because all movements are protected. SUMO validation is listed as future work.

### 2.3 Why a single intersection

The official document allows "one or more road intersections". A single intersection is chosen because (a) the GA chromosome stays small and every gene is interpretable, (b) the GP rule can be printed and explained in one expression, (c) the evaluation count stays manageable, and (d) a multi-intersection network would add coordination and offset concerns that the course does not require. The 8-lane, 4-phase layout is still realistic and gives the GA and GP genuine trade-offs between competing movements.

### 2.4 Why these ensemble models

Random Forest (bagging of trees) and Gradient Boosting (sequential boosting) have complementary error behaviour. Ridge regression is a very different, linear, high-bias model. Stacking is chosen because the task is **regression** (predicting counts): a learned non-negative linear combination of model outputs is the natural analogue of weighted soft voting, and it exposes interpretable model weights. A simple averaging ensemble is evaluated as an ablation.

---

## 3. System Architecture and Data Flow

```
                      traffic/config.py  (all constants, seeds, presets)
                                  |
                      traffic/scenarios.py
         (scenario specs -> seeded Poisson arrival arrays, cached)
                                  |
            +---------------------+------------------------+
            |                                              |
   traffic/simulator.py                            traffic/prediction.py
 (TrafficEnv, run_episode, metrics, cost)     (features, RF/HGB/Ridge, stacking,
            |                                  prediction cache per scenario)
            |                                              |
   traffic/controllers.py  <---- PA (predicted arrivals) ---+
   FixedTime (baseline, GA plan), GPController
            |
   +--------+---------+
   |                  |
traffic/ga.py     traffic/gp.py     (evolve using TRAIN scenarios only)
   |                  |
   +--------+---------+
            |
   run_experiments.py  (CLI stages: baseline, ga, predict, gp, gp_ens, evaluate, all)
            |
   results/*.csv, *.json, figures/, traces/, models/
            |
   traffic/evaluation.py (aggregation, stats, figures)      app.py (Streamlit)
                                                            traffic/viz.py (SVG, plotly)
```

**Pipeline order** (each stage reads the artifacts of earlier stages):

1. `baseline`: evaluate the fixed-time baseline on train and validation scenarios (sanity and calibration).
2. `ga`: 3 independent GA runs, champion selected on validation.
3. `gp`: 3 independent GP runs (no prediction terminal), champion selected on validation.
4. `predict`: build datasets, train the ensemble, evaluate on validation and test, cache predictions.
5. `gp_ens`: 3 independent GP runs with the extra terminal `PA`.
6. `evaluate`: evaluate all controllers on the 60 test scenarios, write all result files and figures.

Stages `ga`, `gp`, `predict` are independent of each other. `gp_ens` requires `predict`. `evaluate` requires all of them.

---

## 4. Traffic Simulation Specification

All numbers in this section live in `traffic/config.py` (Appendix A). Codex MUST NOT hard-code them elsewhere.

### 4.1 Road layout, lanes and movements

One four-way intersection with approaches N, E, S, W. Each approach has **two lanes** at the stop line:

* **T lane**: through and right-turn vehicles (right turns are assumed conflict-free).
* **L lane**: left-turn vehicles (protected left turn).

Lane index order (MUST be used everywhere):

| Index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Lane | N_T | N_L | E_T | E_L | S_T | S_L | W_T | W_L |

Turn split: left 20% (L lane), through plus right 80% (T lane). The unseen test pattern `heavy_left` uses 35% left.

### 4.2 Signal phases

Four protected phases, no conflicting movements ever green together:

| Phase | Name | Green lanes (indices) |
|---|---|---|
| P0 | NS through | N_T, S_T (0, 4) |
| P1 | NS left | N_L, S_L (1, 5) |
| P2 | EW through | E_T, W_T (2, 6) |
| P3 | EW left | E_L, W_L (3, 7) |

`PHASE_LANES = [(0,4),(1,5),(2,6),(3,7)]`.

### 4.3 Time model and vehicle model

* Time step `dt = 1 s`. Episode horizon `HORIZON = 1800 s` (30 minutes).
* A vehicle **spawns** at second `t_s` at the start of the approach link. It needs `APPROACH_TIME = 10 s` free-flow travel to reach the stop line and **joins the queue** at `t_s + 10`.
* Queues are FIFO per lane. Only the stop-line queue counts as "queued".
* A vehicle that is discharged at second `t_d` finishes crossing at `t_d + CROSSING_TIME` (`3 s`). Free-flow travel time is therefore `10 + 3 = 13 s`.
* Per-vehicle **waiting time** = `t_d − (t_s + 10)`. Vehicles still queued at the end of the episode contribute `HORIZON − (t_s + 10)`. Vehicles still on the approach link have waiting time 0.
* Per-vehicle **travel time** = `min(t_d + 3, HORIZON) − t_s` for discharged vehicles, and `HORIZON − t_s` for vehicles never discharged (a lower bound, documented).

### 4.4 Signal state machine and safety rules

States: `GREEN(phase)` and `CLEARANCE(next_phase)`.

| Rule | Value | Notes |
|---|---|---|
| Yellow + all-red clearance | 3 s + 1 s = `CLEARANCE_TIME = 4 s` | No discharge during clearance. |
| Start-up lost time | `STARTUP_LOST = 2 s` | No discharge during the first 2 green seconds. |
| Minimum green | `MIN_GREEN = 8 s` | Switch requests before this are **rejected and counted** (`rejected_requests`). |
| Maximum green | `MAX_GREEN = 60 s` | Hard-enforced by the environment; it calls the controller at the boundary even off its normal decision interval and overrides the result with the next cyclic phase. |
| GP maximum-red service request | `MAX_RED = 120 s` | At a GP decision, the longest-unserved non-current phase is requested when its `since_green` reaches this threshold. This is a controller service-request threshold, not an exact hard service deadline: if it coincides with `MAX_GREEN`, the environment's hard cyclic maximum-green override takes precedence. The GP retries at subsequent decisions; minimum green and clearance remain enforced. |
| Phase order | Any phase may follow any phase | GP can skip phases. GA and baseline use cyclic order P0→P1→P2→P3. |

Environment safety is **hard-coded** so that no controller can produce a physically unsafe sequence. "Unsafe behaviour" in the GP fitness therefore means **premature switch requests** (flicker) and **starvation** (very long maximum waits), measured through `rejected_rate` and `max_vehicle_wait` (U3 in Section 1.3). The wait penalty alone does not guarantee service. GP requests the longest-unserved non-current phase at the `MAX_RED` threshold; this is not an independent hard deadline. At a simultaneous `MAX_GREEN` boundary the environment overrides the GP request and starts the next cyclic phase. Subsequent GP decisions retry overdue phases, and hard maximum-green rotation prevents the current phase being held indefinitely. Minimum green and clearance remain enforced. Tests cover the simultaneous-boundary precedence and eventual phase service; reporting must not describe `MAX_RED` as an independent hard guarantee.

### 4.5 Saturation flow and discharge

* T lanes: `SAT_T = 0.5 veh/s` (1800 veh/h). L lanes: `SAT_L = 0.4 veh/s` (1440 veh/h).
* Discharge uses a **credit accumulator** per lane. At green onset: `credit = 1 − sat` (so the first vehicle leaves immediately after start-up). In every discharge second:

```
credit += sat
while credit >= 1 and queue not empty:
    pop vehicle; credit -= 1; record wait and completion
if queue is empty:
    credit = min(credit, 1.0)
```

This gives exactly 1 vehicle per 2 s on T lanes and about 1 per 2.5 s on L lanes.

### 4.6 Environment step (normative pseudocode)

```
state: phase=0, state=GREEN, tin=0 (green seconds elapsed), clear_left=0, next_phase=None
       last_green_end[4]=0, queues[8] (deque of spawn times), credit[8]
for t in 0..HORIZON-1:
    # (a) arrivals reaching the stop line
    if t >= APPROACH_TIME:
        for lane l: push counts[l, t-10] copies of spawn time (t-10) into queues[l]
    # (b) controller decision (regular interval, plus at the hard maximum-green boundary)
    if state == GREEN and (t % controller.decision_interval == 0 or tin >= MAX_GREEN):
        want = controller.decide(observation(t))
        decisions += 1
        if want is not a finite integer in {0, 1, 2, 3}:
            invalid_controller_decisions += 1  # ignore; retain current phase
            want = phase
        if tin >= MAX_GREEN:
            want = (phase + 1) % 4  # hard maximum-green safety override
        if want != phase:
            if tin >= MIN_GREEN:
                state = CLEARANCE; clear_left = 4; next_phase = want
                last_green_end[phase] = t; n_switches += 1
            else:
                rejected_requests += 1          # request ignored
    # (c) signal and discharge
    if state == GREEN:
        if tin >= STARTUP_LOST: discharge (4.5) for lanes in PHASE_LANES[phase]
        tin += 1
    else:  # CLEARANCE
        clear_left -= 1
        if clear_left == 0:
            state = GREEN; phase = next_phase; tin = 0
            credit[l] = 1 - sat[l] for lanes of the new phase
    # (d) statistics
    total_queue[t] = sum(len(q)); max_queue = max(max_queue, max(len(q)))
    (optional) trace row
at end: add waits and travel times of vehicles still queued / approaching
```

Ordering matters: arrivals first, decision second, discharge third, statistics last. Codex MUST implement exactly this order because tests check hand-computed cases.

### 4.7 Observation given to controllers

An `Observation` (dataclass) at second `t`:

| Field | Meaning |
|---|---|
| `time` | `t` |
| `phase` | Current green phase (0–3) |
| `time_in_phase` | `tin` (green seconds elapsed) |
| `queues[8]` | Queue length per lane |
| `head_wait[8]` | Waiting time of the head vehicle per lane (0 if empty) |
| `sum_wait[8]` | Sum of waiting times of queued vehicles (maintained in O(1) with a running sum of entry times) |
| `approaching[8]` | Vehicles on the approach link not yet in the queue (from the prefix sum of arrival counts over the last 10 s) |
| `since_green[4]` | Seconds since each phase last ended its green (0 for the current phase; initial value = `t`) |
| `pred[4]` | Predicted arrivals in the next 60 s per phase, or `None` if no predictor is used |

At the prediction-provider boundary, require an arrival array with shape `(8, 1800)`, finite non-negative integer counts, and a valid scenario. Reject malformed, empty, or non-finite inputs with a clear `ValueError`; do not silently broadcast or pad them. For GP arithmetic, convert a non-finite terminal value to 0, clip finite or infinite intermediate results to `[−1e6, 1e6]` (NaN becomes 0), and clip predicted arrival counts below 0 to 0. A GP+Ensemble controller with `obs.pred is None` or a malformed prediction vector raises a clear `ValueError` before scoring phases.

### 4.8 Episode metrics and the cost function

Per-episode metrics (names are fixed and used as CSV columns):

| Metric | Definition |
|---|---|
| `avg_wait` | Mean waiting time over **all spawned vehicles** (s) |
| `wait_p95` | 95th percentile of vehicle waiting time (s) |
| `max_vehicle_wait` | Maximum vehicle waiting time (s) |
| `avg_queue` | Mean over time of the **total** queue over all 8 lanes (veh) |
| `avg_queue_per_lane` | `avg_queue / 8` |
| `max_queue` | Maximum over time and lanes of a single lane queue (veh) |
| `total_travel_time_h` | Sum of vehicle travel times (vehicle-hours) |
| `avg_travel_time` | Mean vehicle travel time (s) |
| `throughput` | Vehicles discharged at the stop line during the episode |
| `throughput_veh_per_h` | `throughput × 3600 / HORIZON` |
| `unserved_fraction` | `1 − throughput / n_spawned`; defined as 0 when `n_spawned = 0` |
| `n_spawned`, `decisions`, `n_switches`, `rejected_requests`, `invalid_controller_decisions`, `rejected_rate` | `rejected_rate = rejected_requests / decisions`; defined as 0 when `decisions = 0` |
| `cost` | Shared episode cost (below) |
| `runtime_s` | Wall-clock seconds of `run_episode` (excluded from determinism checks) |

For `n_spawned = 0`, `avg_wait`, `wait_p95`, `max_vehicle_wait`, `avg_travel_time`, `unserved_fraction`, total travel time, queues, and throughput are 0, so episode cost is 0. Controller-operation counters (`decisions`, `n_switches`, `rejected_requests`, and `invalid_controller_decisions`) remain deterministic and may be nonzero; `rejected_rate` is 0 if there are no decisions. Empty-queue head waits and per-phase `AW` are 0. All metric and cost outputs must be finite; no empty reduction or division by zero is allowed.

**Shared episode cost** (minimise; used by GA, GP, validation selection, and the comparison):

```
cost = 0.40 * (avg_wait / 30)
     + 0.20 * (avg_queue / 20)
     + 0.10 * (max_queue / 30)
     + 0.10 * (max_vehicle_wait / 180)
     + 0.20 * (unserved_fraction / 0.10)
```

Justification of each term (this goes into the report):

* `avg_wait` (weight 0.40): the main driver-experience metric and the standard intersection performance measure.
* `avg_queue` (0.20): measures congestion over time and spill-back risk; it complements waiting time because two controllers can have equal mean wait but different queue build-up.
* `max_queue` (0.10): penalises local spill-back onto upstream roads.
* `max_vehicle_wait` (0.10): fairness and anti-starvation; stops a rule from ignoring a minor movement.
* `unserved_fraction` (0.20): throughput proxy; discourages leaving demand unserved at the end of the episode.

Each term is divided by a reference scale so that a "bad" value is about 1. Weights sum to 1.0. The cost weights and scales are constants in `config.py` and MUST NOT be tuned to favour any controller.

---

## 5. Baseline and Controller Interface

### 5.1 Baseline: fixed-time controller

A classic pre-timed plan, cyclic phase order P0→P1→P2→P3:

| Phase | Green (s) |
|---|---|
| P0 NS through | 30 |
| P1 NS left | 15 |
| P2 EW through | 30 |
| P3 EW left | 15 |

Clearance 4 s per phase, so `cycle = 30+15+30+15 + 4×4 = 106 s`. The baseline is intentionally a sensible, untuned textbook plan (longer through greens, shorter protected-left greens). It is **not** optimised for any scenario. The same `FixedTimeController` class is reused by the GA (with GA-decoded plans), so the only difference between baseline and GA is the plan values.

### 5.2 Controller interface

```python
class Controller(Protocol):
    name: str
    decision_interval: int            # seconds between decisions
    def reset(self, scenario) -> None: ...
    def decide(self, obs: Observation) -> int: ...   # desired phase 0..3
```

| Controller | `decision_interval` | Behaviour |
|---|---|---|
| `FixedTimeController(plan_a, plan_b=None, switch_time=900)` | 1 s | Returns `(phase+1)%4` when `obs.time_in_phase >= green[phase]`, else the current phase. Uses plan A while `obs.time < switch_time`, plan B afterwards. If `plan_b` is `None`, plan A is used throughout (baseline). |
| `GPController(tree, use_pred=False)` | 5 s | Section 7.9. The environment also calls it when `time_in_phase` reaches `MAX_GREEN`, even when that second is off the regular decision interval. |

`run_episode(controller, scenario_data, record_trace=False) -> (metrics: dict, trace: list | None)` is the single entry point used by every experiment, test and the dashboard.

---

## 6. Genetic Algorithm Specification

### 6.1 Goal

Optimise a **time-of-day fixed-time signal plan**: cycle length and phase green durations, separately for the first half and the second half of the episode (demand patterns shift or surge within an episode, so a single plan is a weaker hypothesis space).

### 6.2 Chromosome

A real-valued vector of 10 genes:

```
[ C_A, w_A0, w_A1, w_A2, w_A3,   C_B, w_B0, w_B1, w_B2, w_B3 ]
   plan A (t < 900 s)               plan B (t >= 900 s)
```

| Gene | Meaning | Bounds |
|---|---|---|
| `C_*` | Cycle length (s), rounded to an integer at decode time | [60, 140] |
| `w_*i` | Relative green weight of phase `i` | [0.1, 1.0] |

### 6.3 Decoding with constraint repair (deterministic)

For each plan:

```
G = round(C) - 4*CLEARANCE_TIME            # total green time available (cycle minus 16 s)
raw_i = G * w_i / sum(w)
g_i = clip(round(raw_i), MIN_GREEN, MAX_GREEN)
diff = G - sum(g)
while diff != 0:
    if diff > 0: choose phase with largest (raw_i - g_i) among g_i < MAX_GREEN; g_i += 1; diff -= 1
    else:        choose phase with largest (g_i - raw_i) among g_i > MIN_GREEN; g_i -= 1; diff += 1
    (ties broken by lowest phase index; stop if no phase can change)
realised cycle = sum(g) + 16
```

All constraints (min 8 s, max 60 s green, cycle within bounds) hold for every individual. The realised cycle is reported. The result is a `FixedTimeController(plan_a, plan_b, switch_time=900)`.

### 6.4 Fitness

```
GA_fitness(genome) = mean over TRAIN scenarios of episode_cost(run_episode(decode(genome), scenario))
```

Minimised. Identical decoded plans are cached within each independent run (a dictionary keyed by the tuple of both decoded plans), so duplicate individuals are not re-simulated. `fitness_evaluation_calls` counts requests, including cache hits; `unique_fitness_evaluations` counts cache misses; `simulation_episodes = unique_fitness_evaluations × number_of_train_scenarios`. Report all three. With no cache hits, one full run makes 1,560 calls and at most 28,080 training simulation episodes; three runs make 4,680 calls and at most 84,240 training episodes. Validation adds 3 × 9 = 27 episodes for each run's best genome.

### 6.5 Operators (all justified in the report)

| Component | Choice | Justification |
|---|---|---|
| Initialisation | Uniform random in bounds (no baseline injection) | GA evolves from scratch; no unfair advantage. |
| Selection | Tournament, size 3 | Simple, robust, adjustable selection pressure, no fitness scaling needed for a minimisation problem. |
| Crossover | BLX-α blend crossover, α = 0.3, applied with probability 0.9 | Standard for real-coded GAs, can explore slightly outside parent range, clipped to bounds. |
| Mutation | Per-gene Gaussian, probability 0.15, σ = 0.10 × (upper − lower), clipped | Small local perturbations, keeps feasibility. |
| Elitism | 2 best individuals copied unchanged | Monotone best fitness. |
| Population / generations | 40 / 40 | Fixed budget. Per run: `fitness_evaluation_calls = 40 + 40 × (40 − 2) = 1,560` before cache hits; maximum 1,560 unique evaluations. |
| Termination | Fixed generation count | Equal budget in all runs. |
| Independent runs | Seeds `[11, 22, 33]` | Reports variability. |
| RNG | One `random.Random(seed)` instance per run | No global RNG use. |

### 6.6 Evaluation procedure

1. Evolve on the 18 **training** scenarios.
2. After each run, evaluate the best genome on the 9 **validation** scenarios.
3. The **champion** is the run with the lowest validation mean cost.
4. The champion and every run's best are evaluated on the **test** scenarios in the `evaluate` stage only.

### 6.7 Logged output

* `results/ga_history_run{seed}.csv`: `generation, best_cost, mean_cost, worst_cost, cumulative_fitness_evaluation_calls, cumulative_unique_fitness_evaluations, cumulative_training_episodes, elapsed_s`.
* `results/ga_best.json`: champion genome, decoded plans (greens, cycle), train cost, validation cost, fitness evaluation calls, unique evaluations/cache misses, train/validation/test episode counts, runtime, and all runs' summaries.

---

## 7. Genetic Programming Specification

### 7.1 Goal

Evolve a **reusable adaptive control rule** as a program (expression tree). Unlike GA, GP does not tune a fixed vector; it evolves the **structure** of the decision logic.

### 7.2 Representation

A **priority-function** tree. The tree maps traffic terminals of one phase `p` to a real number, `score(p)`. The controller evaluates the same tree for the four phases and picks the highest score. One evolved expression therefore controls the entire intersection.

Tree nodes are tuples or small classes: `("fn_name", child, ...)`, `("term", NAME)`, `("const", value)`. Trees MUST be JSON-serialisable.

### 7.3 Terminal set (traffic information available to the rule)

For phase `p` with lanes `(a, b)`, computed from the observation:

| Terminal | Definition |
|---|---|
| `Q` | `queues[a] + queues[b]` (queued vehicles served by the phase) |
| `QMAX` | `max(queues[a], queues[b])` |
| `HW` | `max(head_wait[a], head_wait[b])` (longest-waiting vehicle, s) |
| `AW` | `(sum_wait[a]+sum_wait[b]) / Q` (average wait of queued vehicles; 0 if `Q = 0`) |
| `AP` | `approaching[a] + approaching[b]` (vehicles about to arrive) |
| `SG` | `min(since_green[p], 300)` (seconds since this phase last had green) |
| `CG` | `time_in_phase` if `p` is the current phase, else 0 |
| `CUR` | 1 if `p` is the current phase, else 0 (enables hysteresis; switching costs 6 s of lost time) |
| `QO` | Total queue on all other phases |
| `PA` | **Only in the GP + Ensemble variant:** ensemble-predicted arrivals in the next 60 s for phase `p` |
| ERC | Ephemeral random constant, uniform in [−10, 10], one decimal |

### 7.4 Function set (7 functions; at least 5 required)

| Function | Arity | Semantics |
|---|---|---|
| `add(a,b)` | 2 | `a + b` |
| `sub(a,b)` | 2 | `a − b` |
| `mul(a,b)` | 2 | `a × b` |
| `pdiv(a,b)` | 2 | Protected division: `1.0` if `|b| < 1e-3`, else `a / b` |
| `max(a,b)` | 2 | Maximum |
| `min(a,b)` | 2 | Minimum |
| `if_gt(a,b,c,d)` | 4 | `c` if `a > b` else `d` (conditional logic) |

All results are clipped to `[−1e6, 1e6]`; NaN becomes 0 and positive/negative infinity clips to the corresponding bound, so no program can crash or overflow because of numeric terminals or intermediate results.

### 7.5 Size and complexity constraints

| Constraint | Value |
|---|---|
| Initial tree depth | 2–4 (ramped half-and-half: half "full", half "grow") |
| Maximum depth | 6 |
| Maximum nodes | 35 |
| Offspring violating limits | Re-sampled up to 5 times, otherwise replaced by a copy of a parent |
| Parsimony pressure | `0.002 × nodes` in fitness |

### 7.6 Evolution strategy

| Component | Choice |
|---|---|
| Population / generations | 50 / 25 (generation 0 plus 25 evolution steps; 1,250 fitness calls per run before cache hits: `50 + 25 × (50 − 2)`) |
| Selection | Tournament, size 5 |
| Crossover | Subtree crossover, probability 0.80 (crossover point: 90% internal node, 10% leaf) |
| Mutation | Subtree mutation, probability 0.15 (replace a random subtree with a new grown tree of depth 1–3) |
| Reproduction | Copy, probability 0.05 |
| Elitism | 2 best programs copied |
| Hall of fame | Best 5 distinct programs seen over all generations (by training fitness) |
| Runs | Seeds `[101, 202, 303]` for GP, the same seeds for GP + Ensemble |
| RNG | `random.Random(seed)` instance per run |
| Evaluation cache | By canonical expression string, within each independent run |

### 7.7 Fitness

```
GP_fitness(tree) = mean over TRAIN scenarios of episode_cost
                 + 0.20 * mean over TRAIN scenarios of rejected_rate
                 + 0.002 * nodes(tree)
```

When a training episode has no spawned vehicles, its shared `episode_cost` is 0; the GP rejection-rate and parsimony terms still apply, so the fitness remains defined and finite.

`fitness_evaluation_calls` counts requests including cache hits; `unique_fitness_evaluations` counts cache misses; each unique evaluation runs once on every training scenario. With no cache hits, one run has at most 1,250 × 18 = 22,500 training episodes. Three runs therefore have at most 3,750 calls and 67,500 training episodes per GP variant. Validate the five distinct hall-of-fame trees from each run on all nine validation scenarios to select that run's validation champion: at most 5 × 3 × 9 = 135 validation episodes per GP variant. Duplicate validation trees may be cached, with misses reported separately.

Rewards: low waiting, queues and unserved demand come from `episode_cost`. Penalties: `rejected_rate` penalises premature switch requests (unsafe flicker), `max_vehicle_wait` inside `episode_cost` penalises starvation, `nodes` penalises complexity. The reported comparison metrics always use the plain `episode_cost` and raw traffic metrics, not the GP-specific penalties.

### 7.8 Compilation for speed

Each tree is compiled once into a Python function by generating source code from the node structure (only from the closed set of node types; never from external text) and calling `eval` with `{"__builtins__": {}}` plus the protected helper functions. A unit test MUST verify that the compiled function equals a straightforward recursive interpreter on random inputs.

### 7.9 How the evolved program selects traffic-light actions

```python
def decide(obs):
    overdue = [p for p in range(4) if p != obs.phase and obs.since_green[p] >= MAX_RED]
    if overdue:
        return max(overdue, key=lambda p: (obs.since_green[p], -p))
    if obs.time_in_phase >= MAX_GREEN:
        return (obs.phase + 1) % 4             # forced cyclic rotation, caps a continuous green
    scores = [program(terminals(obs, p)) for p in range(4)]
    best = argmax(scores)                      # ties: prefer current phase, then lowest index
    return best                                # environment applies min green and clearance
```

The environment invokes the controller at `MAX_GREEN` even if that second is off the regular decision interval. GP also forces the longest-unserved phase when its red time reaches `MAX_RED`; ties go to the lowest phase index. Repeatedly applying this rule guarantees service even if ordinary GP choices alternate among a subset of phases. `MAX_RED` is the wait-to-request bound; service begins after the request is accepted at minimum green and clearance completes. The environment rejects requests before `MIN_GREEN` and applies normal clearance. An invalid decision (not a finite integer in 0–3) is ignored, the current phase is retained, and `invalid_controller_decisions` is incremented.

### 7.10 Readable output and explanation

`gp.py` MUST provide:

* `to_infix(tree)`: human-readable expression, e.g. `if_gt(CUR, 0.5, sub(Q, 3.2), add(mul(HW, 0.4), Q))`.
* `simplify(tree)`: constant folding and trivial identities (`x−x`, `x+0`, `x·1`, etc.), used only for display (the evaluated program stays unchanged).
* `explain_rule(tree, sample_states)`: a text report containing (i) the simplified expression, (ii) the terminals used and their frequencies, (iii) node count and depth, (iv) a decision trace table of 5 sampled decisions from a validation episode showing the four phase scores and the chosen phase.

The result is written to `results/gp_best.json` and `results/gp_ens_best.json` and shown in the dashboard.

### 7.11 Evaluation on unseen conditions

Champions are selected on validation and evaluated on test scenarios that were never used for evolution: different random seeds, and a structurally unseen pattern (`heavy_left`). The report shows in-distribution and unseen-pattern results separately.

---

## 8. Ensemble Learning Specification

### 8.1 Prediction task

**Target:** the number of vehicle arrivals (spawns) to the lanes of phase `p` during the next 60 seconds, `[t, t+60)`.
**Why:** it is the vehicle arrival rate, which the official document names as an example target. It supports signal decisions because an arriving platoon is demand the signal has not yet seen in the queue.

Samples are taken every 5 s (the GP decision interval) at `t = 0, 5, …, 1740` (349 time points), for each of the 4 phases: 1396 rows per scenario. The prediction for `t > 1740` reuses the value at `t = 1740` (documented).

### 8.2 Why this data is leakage-free and cheap

Arrival counts are exogenous: no controller changes them. Features use only arrivals in `[t−w, t)`, i.e. the **past**. Predictions can therefore be computed once per scenario before the simulation and cached (`pred[slot, phase]`, `slot = min(t // 5, 348)`). No sklearn call happens inside the simulation loop. A unit test MUST verify that changing future arrivals does not change features at `t`.

### 8.3 Features (11)

| Feature | Definition |
|---|---|
| `c30`, `c60`, `c120`, `c300` | Arrivals to the phase's lanes in the past 30/60/120/300 s (window clipped at 0) |
| `trend` | `c60 − (c120 − c60)` (recent 60 s minus the previous 60 s) |
| `tot60` | Arrivals over all 8 lanes in the past 60 s |
| `t` | Time in episode (s) |
| `ph0..ph3` | One-hot encoded phase |

### 8.4 Models

| Model | Configuration | Role |
|---|---|---|
| Random Forest | `RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1)` | Bagging, non-linear, low variance |
| Histogram Gradient Boosting | `HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=6, random_state=42)` | Boosting, non-linear, low bias |
| Ridge Regression | `Pipeline(StandardScaler, Ridge(alpha=1.0))` | Linear, strongly different inductive bias |

### 8.5 Ensemble strategy: stacking (primary), averaging (ablation)

**Stacking** (manual, so that groups are handled correctly):

1. Training data = `pred_train` scenarios (Section 9.1).
2. `GroupKFold(n_splits=5)` with `groups = scenario_id` (rows of one scenario never appear on both sides).
3. For each fold, fit the three base models on the training folds and predict the held-out fold: out-of-fold (OOF) predictions.
4. Fit the meta-learner `LinearRegression(positive=True)` on the OOF prediction matrix (3 columns) against the target.
5. Refit each base model on all training data. Final prediction = meta-learner applied to the three base predictions, clipped at 0.

**Justification:** the target is continuous, so voting means weighted averaging. Stacking learns the weights instead of assuming equal weights, positive weights keep it stable and interpretable (weights are reported), and OOF training avoids leakage into the meta-learner. A plain `mean` of the three models is evaluated as the "averaging" ablation.

### 8.6 Evaluation

Reference predictors (not part of the ensemble):

* **Persistence baseline** (the "baseline prediction approach" of the official document): `ŷ = c60`.
* **Oracle expected-rate reference** (privileged reference, not a deployable predictor): the sum of the scenario generator's known expected arrival rates over the next 60 s. It uses the generating rates, not future realized arrivals, and is never provided to the controller. For squared error, the conditional mean is the Bayes-optimal point forecast and the remaining error reflects Poisson sampling noise; it is not guaranteed to have lower MAE than persistence or any fitted model. Treat it as a reference, not a universal MAE floor.

Evaluated on `val` and `test` scenarios, rows with `t ≥ 300` (full history available), for: persistence, RF, HGB, Ridge, Averaging, Stacking, Oracle.

Metrics: **MAE, RMSE, R²**, overall and by demand level and by pattern (including the unseen `heavy_left`). R² must use finite constant-target behavior: 1 when the prediction is exact and 0 when the target is constant but predictions are not exact. Select the "best individual model" by validation MAE, freeze that choice, and use it for the percentage error reduction and paired per-scenario Wilcoxon test on the independent test set. Stacking weights are reported. If the comparator's error is zero, percentage reduction is 0 when both errors are zero and otherwise reported as not applicable (never as NaN or infinity).

### 8.7 Training cost

The training time of each model and of the stack is recorded and written to `computational_cost.csv`.

### 8.8 How predictions influence traffic control

* **GP + Ensemble controller:** terminal `PA` is the ensemble's predicted 60-second arrivals for the phase. GP is evolved separately with `PA` in the terminal set, with the same settings and the same run seeds as the plain GP. The difference between GP and GP+Ensemble is therefore a clean ablation of the value of predictions.
* At simulation time `t`, `PA` is produced only from features built from arrivals before `t`; the controller never reads realized counts in `[t, t+60)`, future scenario data, or the privileged Oracle reference.
* Prediction caches for training, validation and test scenarios are produced from the **one** ensemble trained on `pred_train`. `pred_train` seeds are disjoint from GP/GA training scenarios, so GP never sees optimistic in-sample predictions.
* **Decision support in the dashboard:** the live view overlays predicted vs actual arrivals per phase.
* Limitation for the report: arrivals are synthetic with smooth patterns by construction, so predictability is higher than for real traffic.

---

## 9. Experimental Design

### 9.1 Scenario sets (fixed and independent)

A scenario is the tuple `(level, pattern, seed)`. The arrival array is generated from `seed` only.

| Set | Purpose | Levels | Patterns | Seeds | Count |
|---|---|---|---|---|---|
| `train` | GA and GP evolution | low, medium, high | constant, shift, surge | 1000–1017 (2 per combination) | 18 |
| `val` | Champion selection, sanity checks | low, medium, high | constant, shift, surge | 2000–2008 (1 per combination) | 9 |
| `pred_train` | Fit the ensemble | low, medium, high | constant, shift, surge | 3000–3062 (7 per combination) | 63 |
| `test` | **Final, independent comparison** | low, medium, high | constant, shift, surge, **heavy_left** | 9000–9059 (5 per combination) | 60 |

Rules (enforced by tests):

* Seed ranges are disjoint. Scenario IDs follow `{set}_{level}_{pattern}_{k}`.
* The `test` set is read **only** by the `evaluate` stage (plus the test-set prediction evaluation inside `predict`). Evolution, selection, ensemble fitting and tuning never touch it.
* `heavy_left` appears only in `test`: it is a structurally unseen traffic condition for GA, GP and the predictor.
* `pred_train` seeds never overlap `train`.

### 9.2 Demand model

Mean flow per approach (veh/h): **low = 250, medium = 400, high = 550** (intersection totals 1000, 1600, 2200 veh/h). For a scenario with seed `s`, `rng = np.random.default_rng(s)`. Draw in this order:

1. `jitter ~ U(0.9, 1.1)`: multiplies the level flow.
2. `rho ~ U(0.7, 1.3)`: direction imbalance. N and S approaches use `rho`, E and W use `2 − rho`.
3. For `surge` only: `axis ~ randint(0, 2)` (0 = NS, 1 = EW) and `centre ~ U(600, 1200)`.

Time multipliers (per axis), `t = 0..1799`:

| Pattern | NS multiplier | EW multiplier |
|---|---|---|
| `constant` | 1 | 1 |
| `shift` | `1.3 − 0.6 t / 1800` | `0.7 + 0.6 t / 1800` |
| `surge` | `1 + 0.5 exp(−0.5((t−centre)/150)²)` on the chosen axis, 1 on the other | likewise |
| `heavy_left` | 1 | 1 (left share = 0.35 instead of 0.20) |

Lane rate (veh/s) = `flow_level × jitter × axis_factor × multiplier(t) / 3600`, split by turn share between T and L lanes. Arrival counts per lane per second: `rng.poisson(rate)`, array shape `(8, 1800)`, dtype `int16`. Same scenario → identical array for every controller (common random numbers). Arrival arrays are cached per scenario in memory.

### 9.3 Random seeds summary

| Purpose | Seeds |
|---|---|
| Scenarios | See 9.1 |
| GA runs | `[11, 22, 33]` |
| GP runs | `[101, 202, 303]` |
| GP + Ensemble runs | `[101, 202, 303]` |
| sklearn `random_state` | `42` |
| `GroupKFold` | Deterministic (no shuffle) |

No global RNG (`random.seed`, `np.random.seed`) is relied upon. Every random source is an explicitly seeded instance.

### 9.4 Fair comparison protocol

All controllers on the test set share identical:

* scenario set and arrival arrays (each controller/run instance receives one episode per scenario; the fixed arrival array and deterministic simulator make repeats of the same controller/scenario identical, so variability comes from the 60 different scenarios and the independent evolutionary runs);
* simulator constants, horizon, warm start (empty network at `t=0`), metrics and cost;
* no learning or adaptation at test time.

**Episodes per scenario:** the champion plan/program and all three run-best plans/programs are evaluated once on each of the same 60 scenarios (the champion is one of the run-best entries); baseline is evaluated once per scenario. Results are grouped by `controller, run_seed` for evolved methods and by `controller` for baseline. Champion rows are used for the headline paired comparisons and statistical tests; per-run summaries produce the robustness mean ± standard deviation. Thus every run-specific comparison uses the same scenarios and spawn counts, while the baseline is a single common reference. The simulator is deterministic for a fixed arrival array and controller. Runtime repeats are measurements only and are excluded from deterministic result comparisons.

Controllers compared:

| Controller key | Description |
|---|---|
| `baseline` | Fixed-time 30/15/30/15 |
| `ga` | GA-optimised two-plan fixed-time controller |
| `gp` | GP-evolved adaptive rule, no prediction |
| `gp_ens` | GP-evolved adaptive rule with ensemble prediction terminal `PA` |

For `ga`, `gp`, `gp_ens`: the **champion** (best validation cost over its 3 runs) is the headline result. Mean ± std over the 3 runs is reported as a robustness table. Prediction models are compared on the same 60 test scenarios (rows `t ≥ 300`).

### 9.5 Statistical analysis

On the 60 test scenarios, for each champion vs baseline (and `gp_ens` vs `gp`, and `ga` vs `gp`):

* mean and standard deviation of every metric;
* percentage change vs baseline;
* paired Wilcoxon signed-rank test (`scipy.stats.wilcoxon`) on `avg_wait` and `cost`; if every paired difference is zero, report statistic 0 and p-value 1 rather than calling a degenerate test;
* win rate: fraction of scenarios where the controller has lower cost than the baseline.

Results are split by demand level, and in-distribution patterns (`constant, shift, surge`) vs unseen pattern (`heavy_left`).

### 9.6 Output files (all under `results/`)

| File | Content |
|---|---|
| `scenarios.csv` | `scenario_id, set, level, pattern, seed, jitter, rho, left_share, n_spawned_total` |
| `baseline_train_val.csv` | Baseline metrics on train and val (calibration) |
| `ga_history_run{seed}.csv` | GA convergence per generation |
| `ga_best.json` | Champion genome, decoded plans, costs, evaluations, runtime, all runs |
| `gp_history_run{seed}.csv`, `gp_ens_history_run{seed}.csv` | `generation, best_fitness, mean_fitness, best_nodes, mean_nodes, best_depth, cumulative_fitness_evaluation_calls, cumulative_unique_fitness_evaluations, cumulative_training_episodes, elapsed_s` |
| `gp_best.json`, `gp_ens_best.json` | Champion tree (JSON), infix string, simplified string, nodes, depth, terminals used, train and validation costs, fitness evaluation calls, unique evaluations/cache misses, train/validation/test episode counts, runtime, explanation trace, all runs |
| `models/ensemble.joblib` | Fitted base models and meta-learner |
| `prediction_metrics.csv` | `model, split, group_type, group, MAE, RMSE, R2, n_rows` |
| `prediction_test_samples.csv` | Row-level `scenario_id, t, phase, y_true` + each model's prediction (test set) |
| `stacking_weights.json` | Meta-learner weights and intercept |
| `test_episode_metrics.csv` | Columns: `controller, run_seed, is_champion, scenario_id, level, pattern, seed` + all metrics of 4.8 |
| `summary_by_controller.csv`, `summary_by_level.csv`, `summary_by_group.csv` | Headline champion metrics and % vs baseline, plus run-level mean ± std for the three independent evolved runs; pair champion rows with the single baseline series |
| `stat_tests.csv` | Pairwise Wilcoxon results |
| `computational_cost.csv` | Per method: fitness evaluation calls, unique evaluations/cache misses, training/validation/test simulation episodes, training wall-clock time, mean test runtime per episode |
| `traces/{controller}_{scenario_id}.csv` | Per-second trace (time, phase, state, 8 queues, 8 approaching) for 3 representative test scenarios (one per level, pattern `shift`) and all four controllers |
| `figures/*.png` | Figures listed in 9.8 |
| `report_tables.md` | Markdown tables generated from the real CSVs, ready to paste into the report |
| `run_manifest.json` | Python and package versions, config dump, seeds, stage timestamps |

All files are UTF-8. JSON uses `indent=2`. Runtime columns are named `runtime_*` or `elapsed_*` so that the determinism check can exclude them.

### 9.7 Computational cost reporting

For every method report:

* **GA:** `fitness_evaluation_calls`, `unique_fitness_evaluations` (cache misses), training/validation/test simulation episodes, and wall-clock time.
* **GP and GP+Ens:** the same counts, plus wall-clock time and average program size.
* **Ensemble:** training time per model and for the stack, inference time per scenario (prediction cache build).
* **All controllers:** mean wall-clock runtime of one test episode (decision overhead).

Full-mode accounting (upper bounds assume no duplicate fitness cache hits): GA makes 1,560 fitness calls per run × 3 runs = 4,680 calls and at most 84,240 training episodes, plus 27 validation episodes. Each GP variant makes 1,250 calls per run × 3 = 3,750 calls and at most 67,500 training episodes; validation of five distinct hall-of-fame programs per run adds at most 135 episodes per variant. Baseline calibration uses 18 + 9 = 27 episodes. Final controller evaluation uses 60 baseline episodes plus 3 run-best controllers × 60 scenarios × 3 evolved methods = 600 episodes total (champion results are included, not repeated). Therefore the full pipeline's uncached upper bound is 219,240 evolutionary training episodes and 220,164 simulation episodes including validation, baseline calibration, and final evaluation. Actual counts are lower when cached fitness evaluations hit, and must be read from recorded counters, not inferred from this bound.

The previous runtime estimates are indicative only, not acceptance limits. At the prototype rates of 8 ms per fixed-time episode and 30 ms per GP episode, the episode-only upper-bound arithmetic is about 79 minutes (84,240 × 8 ms + 135,000 × 30 ms, with the remaining episodes adding under a minute); this excludes feature building, evolution, process startup, I/O, and other overhead and is not a verified runtime promise. Measure and report actual time on the implementation machine; multiprocessing speedup is hardware- and overhead-dependent.

### 9.8 Figures (matplotlib PNG for the report; Plotly versions in the dashboard)

1. Intersection layout diagram (lanes, phases).
2. Average waiting time by controller and demand level (bar with std).
3. Box plots of `avg_wait`, `avg_queue`, `max_queue`, `throughput` per controller.
4. Average wait vs demand level line chart (load response).
5. Total queue over time for each controller on representative scenarios (from traces).
6. Phase timeline (Gantt) per controller on one scenario, which shows adaptivity.
7. Histogram of per-vehicle wait (from `wait_p95` plus traces, or stored waits for the representative scenarios).
8. GA convergence (3 runs, best and mean) and GA green splits vs baseline.
9. GP convergence (best fitness) and tree size per generation (bloat check).
10. Champion GP tree drawing.
11. Prediction: MAE/RMSE bars per model; predicted vs actual scatter; predicted vs actual time series on one scenario; stacking weights; error by level.
12. GP vs GP+Ensemble paired per-scenario cost difference.
13. Computational cost bars.
14. In-distribution vs unseen-pattern comparison.

### 9.9 Reproducibility

* All constants in `traffic/config.py`. Each stage writes the config it used into `run_manifest.json`.
* `requirements.txt` with pinned versions (Codex pins the versions it actually installs and tests with).
* A test MUST verify that running the `--quick` pipeline twice gives identical CSVs (excluding runtime columns).
* Worker processes only run deterministic episodes; all random choices happen in the main process.

---

## 10. Streamlit Dashboard Specification

File: `app.py` (layout and interaction) and `traffic/viz.py` (SVG and Plotly helpers). Theme in `.streamlit/config.toml`:

```toml
[theme]
base = "dark"
primaryColor = "#22d3ee"
backgroundColor = "#0b1020"
secondaryBackgroundColor = "#121a30"
textColor = "#e5e7eb"
font = "sans serif"
```

### 10.1 Data policy

The dashboard reads **only** files in `results/` (or the folder named by the environment variable `TRAFFIC_RESULTS_DIR`) and runs real simulations on demand using the saved champion controllers. There are **no hardcoded or fabricated numbers**. If result files are missing, show a clear message with the exact command to produce them (`python run_experiments.py --stage all`) and render nothing else for that panel.

### 10.2 Sidebar controls

* Controller selector: `Baseline`, `GA`, `GP`, `GP + Ensemble`.
* Scenario selection: demand level (low/medium/high), pattern (constant/shift/surge/heavy_left), and a scenario picker from `scenarios.csv` test set. A "custom seed" option generates a new scenario and is labelled "not in the test set".
* Simulation controls: Run, Play/Pause, speed (1×, 5×, 20×), time slider (0–1800 s).
* Option "Compare all controllers on this scenario".

### 10.3 Tabs

| Tab | Content |
|---|---|
| **Live Simulation** | Inline-SVG intersection (lanes, stop lines, vehicles drawn as rectangles in queue positions, approaching vehicles on the link, signal heads coloured by state: green/yellow/red per lane), current phase, time, KPI cards, live queue chart (per lane or total) up to the current time, and predicted vs actual arrival overlay when `GP + Ensemble` is selected. Animation: the simulation is run with `record_trace=True` and the trace is replayed frame by frame with `st.empty()` placeholders (plus the manual time slider). |
| **Controller Comparison** | KPI table and bar charts from `test_episode_metrics.csv`, filter by demand level and pattern group, box plots, load-response chart, % change vs baseline, Wilcoxon results, queue-over-time and phase-timeline plots for the selected scenario computed live for all four controllers. |
| **Prediction Models** | `prediction_metrics.csv`: MAE/RMSE/R² per model, by level and pattern, persistence and oracle reference lines, predicted vs actual scatter, time series, stacking weights. |
| **GA Evolution** | Convergence curves (all runs), champion genome decoded into green splits vs baseline, evaluation counts and runtime. |
| **GP Rule** | Best evolved rule (infix and simplified), tree drawing, terminals used, size and depth, explanation text, decision trace table, GP vs GP+Ens convergence, bloat plot. |
| **Experiment Setup** | Scenario table, seeds, key parameters, computational cost table, reproducibility manifest. |

### 10.4 KPI cards

Cards: average wait, average queue, max queue, throughput, average travel time. Each shows the value for the selected controller and the **percentage difference vs the baseline on the same scenario**, computed live from a baseline run. Use `st.metric` with custom CSS (rounded cards, subtle borders, accent colour `#22d3ee`).

### 10.5 Style rules

Plotly with `template="plotly_dark"` and a consistent palette (baseline grey, GA amber, GP cyan, GP+Ens violet). Cache loaders with `st.cache_data` keyed by file modification time and `st.cache_resource` for the loaded ensemble. Keep the layout wide (`st.set_page_config(layout="wide")`).

---

## 11. Project Structure

```
smart-traffic-ml/
├── README.md                    # install, run, results map, traceability matrix, references
├── requirements.txt             # pinned versions
├── pytest.ini
├── run_experiments.py           # CLI: stages baseline|ga|gp|predict|gp_ens|evaluate|all, --quick, --workers
├── app.py                       # Streamlit dashboard
├── .streamlit/config.toml       # dark theme
├── traffic/
│   ├── __init__.py
│   ├── config.py                # all constants, seeds, scenario lists, quick preset
│   ├── scenarios.py             # Scenario dataclass, scenario sets, arrival generation + cache
│   ├── simulator.py             # Observation, run_episode, metrics, episode_cost
│   ├── controllers.py           # FixedTimeController, GPController, phase_terminals
│   ├── ga.py                    # genome, decode/repair, operators, evolve()
│   ├── gp.py                    # tree nodes, generation, operators, compile, evolve(), infix, simplify, explain
│   ├── prediction.py            # features, datasets, models, stacking, metrics, prediction cache
│   ├── evaluation.py            # aggregation, statistics, cost table, matplotlib figures, report_tables.md
│   └── viz.py                   # intersection SVG, plotly helpers for the dashboard
├── tests/
│   ├── test_scenarios.py
│   ├── test_simulator.py
│   ├── test_controllers.py
│   ├── test_ga.py
│   ├── test_gp.py
│   ├── test_prediction.py
│   ├── test_experiments.py      # quick-mode pipeline smoke + determinism (marked slow)
│   └── test_dashboard.py        # Streamlit AppTest smoke
├── docs/
│   ├── DESIGN_DECISIONS.md      # justifications from Section 2, ambiguities from 1.3
│   ├── REPORT_OUTLINE.md        # report skeleton (14.3)
│   └── DISCUSSION_NOTES.md      # presentation and Q&A preparation (14.4)
└── results/                     # generated by experiments (committed after the final run)
```

### 11.1 File responsibilities

| File | Responsibility |
|---|---|
| `traffic/config.py` | Single place for every constant in Appendix A. Dataclasses `SimConfig`, `GAConfig`, `GPConfig`, `PredConfig`, and `QUICK` preset. |
| `traffic/scenarios.py` | Scenario definitions and fixed sets (`train, val, pred_train, test`), `generate_arrivals(scenario)`, caching, `scenarios.csv` writer. |
| `traffic/simulator.py` | Environment step logic (4.6), observation, metrics, cost, trace recording. No dependency on GA/GP/sklearn. |
| `traffic/controllers.py` | `FixedTimeController`, `GPController`, `phase_terminals(obs, p)`. |
| `traffic/ga.py` | Genome bounds, `decode`, `repair`, selection/crossover/mutation, `evolve(config, seed, scenarios, workers)`, history logging. |
| `traffic/gp.py` | Tree structure, function and terminal sets, random generation, operators, depth and size limits, compile, `evolve(...)`, `to_infix`, `simplify`, `explain_rule`, JSON (de)serialisation. |
| `traffic/prediction.py` | Feature builder, dataset builder, base models, stacking, averaging, persistence and oracle references, metrics, `PredictionProvider` that returns `pred[slot, phase]` arrays. |
| `traffic/evaluation.py` | Test evaluation loop, summary tables, Wilcoxon tests, computational cost table, all matplotlib figures, `report_tables.md`. |
| `traffic/viz.py` | `intersection_svg(frame)`, Plotly figures used by the dashboard. |
| `run_experiments.py` | CLI orchestrating stages, workers (`ProcessPoolExecutor`), logging, manifest. |
| `app.py` | Streamlit UI only. No algorithm code. |

Do not add further modules. Do not add abstract base class hierarchies, plugin systems or config frameworks.

---

## 12. Implementation Batches

Six batches. Each batch MUST leave the project installable, tests passing and the CLI runnable. Codex implements one batch at a time and runs `pytest` before moving on.

---

### Batch 1: Simulator, Scenarios, Baseline

**Objective.** A correct, deterministic, fast simulator with fixed scenario sets and the baseline controller.

**Files to create.** `requirements.txt`, `pytest.ini`, `README.md` (initial), `traffic/__init__.py`, `traffic/config.py`, `traffic/scenarios.py`, `traffic/simulator.py`, `traffic/controllers.py` (FixedTimeController only), `run_experiments.py` (stage `baseline`), `tests/test_scenarios.py`, `tests/test_simulator.py`, `tests/test_controllers.py`.

**Exact requirements.**

1. `config.py` contains every constant from Appendix A (also those used by later batches, defined now).
2. `scenarios.py` implements Section 9.1–9.2 exactly: the four scenario sets, `Scenario` dataclass, `generate_arrivals`, arrival caching, writing `results/scenarios.csv`.
3. `simulator.py` implements Section 4.6 exactly, the observation (4.7), all metrics and the cost (4.8), and optional trace recording (per-second rows: `t, phase, state, queue_0..7, approaching_0..7, pred_0..3`).
4. `FixedTimeController` and the baseline plan 30/15/30/15.
5. `run_experiments.py --stage baseline` evaluates the baseline on `train` and `val`, prints a summary table per level, and writes `results/scenarios.csv` and `results/baseline_train_val.csv`. It also writes the first part of `run_manifest.json`.
6. The `test` set MUST NOT be evaluated here.
7. Include the `--quick` flag and the `--results-dir` option from the start.

**Dependencies.** None.

**Tests that must pass.**

* Scenario determinism: same scenario gives identical arrays; different seeds differ.
* Demand ordering: mean total arrivals low < medium < high.
* Pattern effects: in `shift`, the NS share of arrivals is higher in the first half than in the second half; `heavy_left` has an L-lane share of about 0.35 (tolerance 0.05 on large arrays); `surge` raises arrivals around its centre.
* Set integrity: sizes 18/9/63/60, disjoint seeds, unique IDs, `heavy_left` only in `test`.
* **Hand-computed simulator cases:** (a) one vehicle on lane 0 spawned at `t=0` with phase 0 green: joins queue at 10, discharged at 10, wait 0, travel 13; (b) one vehicle on lane 2 (phase 2 lane) under the baseline waits exactly the number of seconds implied by phase 0, 1 clearances and the start-up time, verified by manual arithmetic in the test; (c) zero demand gives zero traffic-derived metrics and zero cost (signal decisions/switches and measured runtime are operational fields, not traffic-derived metrics).
* **Conservation:** `n_spawned = discharged + still queued + still approaching` at the end of every test episode.
* **Safety:** no vehicle is discharged during clearance or in the first 2 green seconds; no two conflicting lanes discharge in the same second; discharge per green second never exceeds the saturation flow bound; phase durations from the trace equal the baseline greens (±0 s) and cycle is 106 s.
* Min-green: a controller that requests a switch every second yields `rejected_requests > 0` and the switch is ignored before 8 s. Invalid outputs (`None`, non-finite values, non-integral values, or phase IDs outside 0–3) are ignored deterministically, counted in `invalid_controller_decisions`, and cannot bypass clearance or minimum green.
* Determinism: two runs give identical metrics (excluding `runtime_s`).
* Calibration sanity check (Appendix B): runs and prints, does not hard-fail.

**Expected deliverables.** A working simulator, a baseline CLI stage, and `results/scenarios.csv`, `results/baseline_train_val.csv`.

**Acceptance criteria.** `pytest` is green. `python run_experiments.py --stage baseline --quick` finishes in under 30 s. Baseline metrics are monotonic across demand levels (low < medium < high in `avg_wait`) and within the order of magnitude of Appendix B. A fixed-time episode takes well under 50 ms on a normal PC (if not, profile and optimise first).

---

### Batch 2: Genetic Algorithm

**Objective.** Complete GA implementation with logging and champion selection.

**Files to create or modify.** `traffic/ga.py`, `tests/test_ga.py`, update `run_experiments.py` (stage `ga`, `--workers`), update `traffic/config.py` if needed, update `README.md`.

**Exact requirements.**

1. Implement Section 6 exactly: genome, bounds, `decode` with repair, tournament selection, BLX-α crossover, Gaussian mutation, elitism, fitness cache, evaluation counting, three independent runs.
2. Use `random.Random(seed)` only. No global RNG.
3. Parallel evaluation of a population with `ProcessPoolExecutor` when `--workers > 1`. The worker function MUST be a top-level picklable function. Results MUST be identical regardless of the worker count (evaluation order is fixed, aggregation uses the original order).
4. Write `ga_history_run{seed}.csv` and `ga_best.json` (Section 6.7). The champion is selected on validation cost.
5. Quick mode: population 8, generations 4, first 4 train scenarios, first 3 validation scenarios, one run seed.
6. The GA never reads the test set.

**Dependencies.** Batch 1.

**Tests that must pass.**

* `decode` always returns greens within [8, 60], and realised cycle equals `sum(greens) + 16`; the cycle is within bounds up to repair limits for random genomes (property test on 1000 random genomes); repair is deterministic.
* Operators: crossover and mutation keep genes inside bounds; with mutation probability 0 and crossover probability 0 offspring equal parents; tournament selects the best of a size-n sample (seeded check).
* Elitism: best cost per generation is non-increasing.
* Seed reproducibility: same seed gives identical history and best genome; different seeds differ.
* `--workers 1` and `--workers 2` produce identical results.
* Evaluation accounting: `fitness_evaluations == pop + generations × (pop − elite)` (quick-mode formula), and `simulation_episodes <= fitness_evaluations × n_train`.
* Learning check (quick mode): GA best training cost is less than or equal to the best random genome of generation 0.

**Expected deliverables.** `results/ga_history_run*.csv`, `results/ga_best.json`.

**Acceptance criteria.** `pytest` green. `python run_experiments.py --stage ga --quick` works. A full-mode GA run's final cost is reported honestly next to the baseline on `val` in the console (not required to be lower, but the code path must be correct).

---

### Batch 3: Genetic Programming

**Objective.** Complete tree-based GP producing an interpretable adaptive controller.

**Files to create or modify.** `traffic/gp.py`, add `GPController` and `phase_terminals` to `traffic/controllers.py`, `tests/test_gp.py`, update `tests/test_controllers.py`, update `run_experiments.py` (stage `gp`), update `README.md`.

**Exact requirements.**

1. Implement Sections 7.2–7.11 exactly: terminals (without `PA` in this batch's plain GP, but the code supports `use_pred=True`), 7 functions, ramped half-and-half initialisation, tournament 5, subtree crossover, subtree mutation, reproduction, elitism 2, hall of fame, depth 6 and 35-node limits with re-sampling, fitness with parsimony and `rejected_rate`, evaluation cache, three independent runs.
2. Compile trees to Python functions (7.8) plus a reference recursive interpreter used only in tests.
3. `GPController.decide` as in 7.9, `decision_interval = 5`.
4. `to_infix`, `simplify`, `explain_rule`, JSON serialisation and deserialisation (round-trip exact).
5. Write `gp_history_run{seed}.csv` and `gp_best.json` including infix, simplified, nodes, depth, terminals used, explanation trace. Champion selected by validation `episode_cost` (ties: fewer nodes). Hall-of-fame programs are evaluated on validation.
6. Parallel evaluation as in Batch 2 (same determinism requirement).
7. Quick mode: population 10, generations 3, first 4 train, first 3 val, one run seed.
8. The GP never reads the test set.

**Dependencies.** Batches 1–2 (shared worker pattern).

**Tests that must pass.**

* Every generated and every offspring tree respects max depth 6 and max nodes 35 (property test over 500 random trees and 500 crossover/mutation results).
* Protected division by zero and huge values never raise; NaN/Inf terminals and intermediate results are sanitized/clipped and outputs remain finite.
* Compiled function equals the recursive interpreter on 200 random trees × random terminal values.
* JSON round trip returns an equal tree and identical score.
* `GPController`: ties prefer the current phase; it requests the most overdue non-current phase at the `MAX_RED` threshold; at `time_in_phase >= 60` the environment's next-cyclic-phase override wins, including when it conflicts with an overdue GP request or when the boundary is off the 5-second decision interval; subsequent eligible requests and hard cyclic max-green rotation prevent indefinite starvation; minimum green and clearance hold; a constant program switches only due to these safety overrides; controller is deterministic.
* Environment integration: a GP controller runs a complete episode, respects clearance, and passes the conservation test.
* Same seed gives identical evolution history; `--workers 1` equals `--workers 2`.
* Fitness decomposition test: `fitness == mean_cost + 0.2·mean_rejected_rate + 0.002·nodes` on a handcrafted tree.
* Best training fitness is non-increasing across generations (elitism).
* `explain_rule` runs on the champion and mentions only terminals present in the tree.

**Expected deliverables.** `results/gp_history_run*.csv`, `results/gp_best.json`, a printed readable rule.

**Acceptance criteria.** `pytest` green. `python run_experiments.py --stage gp --quick` prints the evolved rule in readable form and its explanation. No placeholder logic anywhere.

---

### Batch 4: Ensemble Prediction and GP + Ensemble

**Objective.** Train and evaluate the ensemble, then integrate it into control through the `PA` terminal.

**Files to create or modify.** `traffic/prediction.py`, `tests/test_prediction.py`, update `traffic/gp.py` and `traffic/controllers.py` (the `PA` terminal and prediction cache handling), update `run_experiments.py` (stages `predict`, `gp_ens`), update `README.md`.

**Exact requirements.**

1. Implement Section 8 exactly: features (8.3), dataset builder (all rows `t = 0..1740` step 5, 4 phases), three models, manual stacking with `GroupKFold(5)` by scenario, averaging ablation, persistence baseline, oracle reference, metrics MAE/RMSE/R² overall and by level and by pattern for `val` and `test` (rows `t ≥ 300`).
2. Save `results/models/ensemble.joblib`, `prediction_metrics.csv`, `prediction_test_samples.csv`, `stacking_weights.json`, and training times.
3. `PredictionProvider`: returns `pred` array of shape `(349, 4)` for any scenario (batch prediction, one call per scenario), clipped at 0, and is used to fill `obs.pred`. The predictor is trained with `pred_train` only.
4. Stage `gp_ens`: the same GP as Batch 3 with `PA` in the terminal set, prediction caches for train and val scenarios prebuilt in the main process and passed to workers (as numpy arrays). Writes `gp_ens_history_run*.csv`, `gp_ens_best.json`.
5. Quick mode: 9 `pred_train` scenarios, small GP as in Batch 3.
6. Test-set rows are used only for the final prediction evaluation (after training).

**Dependencies.** Batches 1 and 3.

**Tests that must pass.**

* Feature correctness on a hand-built arrival array (known window sums).
* **No leakage:** changing arrivals at times `>= t` leaves the features at `t` unchanged.
* **Controller forecast isolation:** rebuilding a prediction cache after changing arrivals at times `>= t` leaves `pred[slot, phase]` for the slot at `t` unchanged; GP receives that model prediction only, never the target window or realized future counts.
* Target correctness: `y` equals the sum of arrivals in `[t, t+60)` for the phase's lanes.
* Dataset shape: 349 × 4 rows per scenario; `GroupKFold` folds never share a scenario between train and validation parts.
* Stacking: meta weights are non-negative; stacking prediction equals the manual weighted sum plus intercept; the stack reproduces identically with the same seed.
* Reference predictors: persistence equals `c60`; the oracle expected-rate reference is computed from the scenario generator's conditional rates and is not required to beat persistence on MAE. It must never use realized future arrival counts.
* Metrics: MAE and RMSE on a tiny hand-made vector match numpy; RMSE ≥ MAE; constant-target R² follows the finite rules in 8.6.
* `PredictionProvider` output shape `(349, 4)`, finite and non-negative; malformed, empty, or non-finite arrival input raises a clear `ValueError`.
* A `GPController(use_pred=True)` raises a clear error if `obs.pred is None`, has the wrong shape, or contains non-finite values.
* Same seed gives identical `gp_ens` history; `--workers` independence.

**Expected deliverables.** Prediction results, trained ensemble, `gp_ens_best.json`.

**Acceptance criteria.** `pytest` green. `python run_experiments.py --stage predict --quick` and `--stage gp_ens --quick` run. The full-mode `predict` stage finishes within a few minutes and reports whether stacking beats the best individual model **as measured**, without any claim in the code about the outcome.

---

### Batch 5: Full Evaluation, Statistics and Figures

**Objective.** Run the independent test, produce all result files and figures, and make the whole pipeline reproducible.

**Files to create or modify.** `traffic/evaluation.py`, `tests/test_experiments.py`, update `run_experiments.py` (stages `evaluate`, `all`, manifest completion), update `README.md`.

**Exact requirements.**

1. `evaluate` loads the champions (and all runs' best programs and plans) and runs every controller on all 60 test scenarios, with identical arrival arrays. Writes `test_episode_metrics.csv`, `summary_by_*.csv`, `stat_tests.csv`, `computational_cost.csv`, traces for 3 representative scenarios × 4 controllers, `report_tables.md`.
2. All figures of Section 9.8 saved to `results/figures/` as PNG (dark-neutral or white background suitable for a report, consistent colours).
3. In `evaluate`, additionally measure mean per-episode runtime per controller over the test set.
4. `all` runs stages in order `baseline, ga, gp, predict, gp_ens, evaluate`, supports `--quick`, `--workers N`, `--results-dir`, and prints a final console summary table (real numbers only).
5. `run_manifest.json` contains Python and package versions, full config, all seeds, per-stage start and end times.
6. A guard: the `evaluate` stage fails with a clear message if any required earlier artifact is missing.

**Dependencies.** Batches 1–4.

**Tests that must pass.**

* Aggregation: `summary_by_controller` means equal pandas means on a handcrafted metrics frame; percentage change vs baseline correct on a handcrafted example.
* Statistics: Wilcoxon wrapper matches `scipy.stats.wilcoxon` on a small example; win rate computed correctly.
* **Fair comparison test:** for each `run_seed` and controller, test rows cover exactly the same 60 `scenario_id` values and the same `n_spawned` per scenario; the baseline's single 60-row series is the common reference. Champion comparisons pair exactly 60 rows per controller.
* **Independence test:** test scenario IDs and seeds are absent from train, val and pred_train; training code paths never import or request the test set (checked by monkeypatching the scenario-set loader to raise if `test` is requested in stages `ga`, `gp`, `gp_ens`, and in prediction training).
* Smoke test (marked `slow`): `run_experiments.py --stage all --quick --results-dir <tmp>` completes and every file listed in 9.6 exists and is non-empty; figures are created.
* **Determinism test (marked `slow`):** run the quick pipeline twice into two folders; all CSV/JSON files are identical after dropping `runtime_*` and `elapsed_*` columns/fields.

**Expected deliverables.** The full set of result files; a full-mode run's `results/` folder (produced by Codex when the full pipeline is run, real data only).

**Acceptance criteria.** `pytest` green (including slow tests). `python run_experiments.py --stage all --quick` works. The full run is executed once and the results are committed or archived. `report_tables.md` contains only generated numbers.

---

### Batch 6: Dashboard, Documentation and Clean-Setup Verification

**Objective.** Professional Streamlit dashboard, complete documentation, and a verified clean setup.

**Files to create or modify.** `app.py`, `traffic/viz.py`, `.streamlit/config.toml`, `tests/test_dashboard.py`, `README.md` (final), `docs/DESIGN_DECISIONS.md`, `docs/REPORT_OUTLINE.md`, `docs/DISCUSSION_NOTES.md`.

**Exact requirements.**

1. Implement Section 10 completely. All six tabs, KPI cards with live baseline-relative deltas, animated SVG intersection replay with Play/Pause/speed and manual slider, predicted vs actual overlay for `GP + Ensemble`, all charts from real result files.
2. Missing-results handling per 10.1.
3. `viz.intersection_svg(frame)` returns valid SVG for any trace frame (signal colours consistent with state: yellow during the first 3 seconds of clearance, red during the all-red second).
4. README: prerequisites, setup on Windows (PowerShell commands), `pytest`, quick run, full run, dashboard launch, result map, traceability matrix (1.2), limitations, references.
5. `docs/DESIGN_DECISIONS.md`: Section 2 and Section 1.3 content in the student's own explanatory voice, plus all algorithm decisions.
6. `docs/REPORT_OUTLINE.md` per 14.3, with table placeholders that point to files in `results/`.
7. `docs/DISCUSSION_NOTES.md` per 14.4.
8. **Clean-setup verification:** create a new virtual environment in a new folder, run `pip install -r requirements.txt`, `pytest`, `python run_experiments.py --stage all --quick`, `streamlit run app.py` (launch check), then record the verified commands and timings in the README.

**Dependencies.** Batches 1–5.

**Tests that must pass.**

* `viz.intersection_svg` outputs well-formed XML for several frames.
* `streamlit.testing.v1.AppTest` smoke: with a quick-mode results folder the app runs without an exception and shows all six tabs; with an empty results folder it shows the "run experiments first" message and no exception.
* Dashboard numbers equal the CSV numbers (test reads a KPI value from the app and compares to a recomputation from `test_episode_metrics.csv`).
* Full `pytest` suite still green.

**Expected deliverables.** Working dashboard, final docs, clean-setup log.

**Acceptance criteria.** From a clean folder, the commands in the README work exactly as written. The dashboard opens, controllers can be switched, a simulation can be replayed, and every number on screen traces to a file in `results/` or to a live simulation run.

---

## 13. Instructions for Codex

Copy this section as the prompt, together with the entire blueprint file.

```
You are implementing the project described in Smart_Traffic_Management_Blueprint.md.

RULES

1. Read the ENTIRE blueprint before writing any code. Re-read the relevant section
   before each batch.
2. Follow the specified architecture, file structure, algorithms, constants and
   decisions. Do NOT silently change the project scope, add or remove required
   techniques, switch simulators, or change the experimental protocol. If you believe
   a change is necessary, stop and write the proposed change and the reason in
   docs/DESIGN_DECISIONS.md under "Deviations", and keep the original behaviour unless
   the user approves.
3. Implement ONE batch at a time, in order (Batch 1 to Batch 6). Do not start a batch
   until the previous batch's tests pass.
4. After EVERY batch run the full test suite (pytest) and the batch's CLI command.
   Report failures honestly and fix them. Never weaken or delete a test to make it pass
   unless the test itself is wrong, and then explain why.
5. NEVER fabricate experiment results. Every number in CSV/JSON files, figures, the
   dashboard, report_tables.md and the README MUST come from actually executed code.
   Do not hardcode metrics, do not paste invented numbers into documentation. If a
   result is not available yet, say so.
6. NEVER leave placeholder, stub, mock, "TODO" or "pass" implementations for GA, GP,
   the simulator, the ensemble, or evaluation. Every required algorithm must be fully
   working.
7. Keep the code readable and easy to explain during an instructor discussion: clear
   names, short functions, docstrings stating the purpose, type hints, and comments
   for non-obvious logic. No clever one-liners that hide the algorithm. Do not
   over-engineer: no unnecessary classes, frameworks, plugin systems or extra files.
8. Document every important algorithm decision (chromosome encoding, repair,
   operators, terminal and function sets, fitness weights, stacking procedure, leakage
   prevention) in code docstrings and in docs/DESIGN_DECISIONS.md.
9. Make everything reproducible: all constants in traffic/config.py, explicit seeded
   RNG instances (random.Random, numpy default_rng, sklearn random_state), no use of
   global random state, deterministic ordering, results independent of the number of
   workers.
10. Keep the test set strictly independent: it may be used only by the `evaluate` stage
    and by the final prediction evaluation. Evolution, selection, ensemble fitting and
    tuning must never use it.
11. Do not tune any constant (simulator, cost weights, demand levels) to favour a
    particular controller. If calibration of the simulator is needed, base it only on
    baseline behaviour on the train set, record every change in
    docs/DESIGN_DECISIONS.md.
12. Windows compatibility: use pathlib, no shell-specific commands in code, top-level
    picklable functions for multiprocessing, `if __name__ == "__main__":` guards, UTF-8
    for all files, no emoji in console output.
13. Dependencies: only those in Section 2.1. Pin the exact installed versions in
    requirements.txt.
14. Report results honestly. If GA, GP or the ensemble does not beat the baseline in
    some conditions, that is a valid result and must be reported as it is.
15. At the end of Batch 6 verify the project from a clean setup: new virtual
    environment, pip install -r requirements.txt, pytest, python run_experiments.py
    --stage all --quick, then streamlit run app.py. Record the exact commands and
    their outcome in README.md.

AT THE END OF EACH BATCH, reply with:
- files created or modified,
- test results (copy the pytest summary),
- the CLI command that was run and its real output summary,
- any deviations or open questions.
```

---

## 14. Final Deliverables

### 14.1 Checklist

| # | Deliverable | Location |
|---|---|---|
| 1 | Complete Python source code | `traffic/`, `run_experiments.py`, `app.py` |
| 2 | Working simulation | `traffic/simulator.py` |
| 3 | Baseline, GA, GP, GP+Ensemble, ensemble predictor | `controllers.py`, `ga.py`, `gp.py`, `prediction.py` |
| 4 | Reproducible experiment results | `results/` (plus `run_manifest.json`) |
| 5 | CSV and JSON result files | Section 9.6 |
| 6 | Visualisations | `results/figures/`, dashboard |
| 7 | Streamlit dashboard | `app.py` |
| 8 | Automated tests | `tests/` |
| 9 | README with installation and run instructions | `README.md` |
| 10 | Technical report | Written by the student using 14.3 and `results/report_tables.md` |
| 11 | Presentation and discussion notes | `docs/DISCUSSION_NOTES.md`, 14.4 |

### 14.2 Commands that MUST work (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
python run_experiments.py --stage all --quick          # minutes
python run_experiments.py --stage all --workers 4      # full run
streamlit run app.py
```

Optional environment variable: `TRAFFIC_RESULTS_DIR` to point the dashboard at another results folder.

### 14.3 Final technical report structure

1. **Introduction:** problem, objectives, contribution summary.
2. **Background:** GA, GP, ensemble learning (differences between them), traffic signal control basics (phases, cycle, saturation flow, lost time, Webster).
3. **Simulation environment and justification:** custom simulator vs SUMO, layout, phases, vehicle and signal model, scenario generation, assumptions and limitations, alternatives considered.
4. **Experimental setup:** scenario sets, seeds, independent test, metrics, cost function and its justification, fair-comparison protocol, hardware and software.
5. **Baseline:** fixed-time plan and persistence predictor.
6. **Genetic Algorithm:** chromosome, repair, fitness, operators and their justification, parameters, convergence.
7. **Genetic Programming:** terminals, functions, tree limits, fitness with penalties, operators, convergence, bloat, the evolved rule (readable) and its interpretation.
8. **Ensemble learning:** target, features, models, stacking procedure, leakage prevention, prediction metrics, integration into control.
9. **Results:** test results by controller, by demand level, in-distribution vs unseen pattern, statistical tests, prediction results, GP vs GP+Ens ablation, computational cost.
10. **Discussion:** strengths and weaknesses of each approach, where methods fail (for example high-demand switching losses), why predictions did or did not help, role of the noise floor, limitations (synthetic data, queue model, one intersection, protected phases only), threats to validity.
11. **Conclusion and future work:** SUMO validation, multi-intersection coordination, real traffic data, NSGA-II multi-objective, online adaptation.
12. **References** (Section 15, verified).
13. **Appendix:** full parameter table, reproducibility instructions, traceability matrix.

### 14.4 Presentation and discussion preparation notes (to be written into `docs/DISCUSSION_NOTES.md`)

Prepare a 10-minute demonstration order: (1) problem and simulator in the dashboard, (2) baseline run, (3) GA plan and convergence, (4) GP rule on screen read aloud, (5) ensemble metrics and stacking weights, (6) comparison charts, (7) limitations.

Questions the instructor may ask, each needing a prepared answer based on the **actual** results:

* Difference between GA and GP in this project, and why GP's output is a program.
* Why this chromosome? What does the repair do? Why two plans?
* Why tournament selection, BLX-α, Gaussian mutation? What would happen with a larger or smaller mutation rate?
* How does the fitness balance waiting, queues, starvation and throughput? Why these weights?
* How do you prevent GP bloat? What is the effect of parsimony?
* Walk through one decision of the evolved rule.
* Why does the adaptive rule do worse or better at high demand? (switching costs 6 s of lost time per change).
* What is the role of `CUR` and `CG` terminals?
* Why stacking? What do the stacking weights say? Does the ensemble beat its best member, and by how much?
* What is the oracle noise floor and what does it mean for predictions?
* Why can the predictions be computed before the simulation (exogenous arrivals), and is there leakage?
* How is the test independent? What is unseen in the test (seeds and the `heavy_left` pattern)?
* Is the comparison fair (same arrays, same cost)? What does one episode per scenario mean in a deterministic simulator?
* Limitations of the simulator and what would change with SUMO.
* How much computation did each method need?

---

## 15. References

Codex MUST include a reference list in README and the report. The student MUST verify every reference (authors, year, title, venue) against the original source before submission. Software versions are taken from `run_manifest.json`.

1. P. A. Lopez et al., "Microscopic Traffic Simulation using SUMO," in *Proc. IEEE ITSC*, 2018. (cited as the considered but not used simulator)
2. F. V. Webster, *Traffic Signal Settings*, Road Research Technical Paper No. 39, HMSO, 1958. (cycle length and lost time background)
3. J. H. Holland, *Adaptation in Natural and Artificial Systems*, University of Michigan Press, 1975. (GA)
4. L. J. Eshelman and J. D. Schaffer, "Real-coded genetic algorithms and interval-schemata," in *Foundations of Genetic Algorithms 2*, 1993. (BLX-α crossover)
5. J. R. Koza, *Genetic Programming: On the Programming of Computers by Means of Natural Selection*, MIT Press, 1992. (GP)
6. L. Breiman, "Random Forests," *Machine Learning*, 45(1), 2001.
7. J. H. Friedman, "Greedy function approximation: a gradient boosting machine," *Annals of Statistics*, 29(5), 2001.
8. D. H. Wolpert, "Stacked generalization," *Neural Networks*, 5(2), 1992.
9. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR*, 12, 2011.
10. Streamlit documentation, https://docs.streamlit.io (accessed on the date of writing; record the date).
11. Transportation Research Board, *Highway Capacity Manual* (saturation flow concept; the used values 1800 and 1440 veh/h/lane are modelling assumptions, not HCM outputs).
12. P. Virtanen et al., "SciPy 1.0: fundamental algorithms for scientific computing in Python," *Nature Methods*, 17, 2020. (Wilcoxon test)

---

## 16. Appendix A: Master Configuration Table

All values in `traffic/config.py`.

| Group | Constant | Value |
|---|---|---|
| Simulation | `HORIZON` | 1800 s |
| | `DT` | 1 s |
| | `APPROACH_TIME` | 10 s |
| | `CROSSING_TIME` | 3 s |
| | `YELLOW` / `ALL_RED` / `CLEARANCE_TIME` | 3 / 1 / 4 s |
| | `STARTUP_LOST` | 2 s |
| | `MIN_GREEN` / `MAX_GREEN` / `MAX_RED` | 8 / 60 / 120 s |
| | `SAT_T` / `SAT_L` | 0.5 / 0.4 veh/s |
| | `PHASE_LANES` | `[(0,4),(1,5),(2,6),(3,7)]` |
| | `PHASE_SWITCH_TIME` for GA plans | 900 s |
| Demand | `LEVEL_FLOW` | low 250, medium 400, high 550 veh/h per approach |
| | `LEFT_SHARE` / `LEFT_SHARE_HEAVY` | 0.20 / 0.35 |
| | `JITTER_RANGE`, `RHO_RANGE` | (0.9, 1.1), (0.7, 1.3) |
| | `SURGE_AMPLITUDE`, `SURGE_SIGMA`, `SURGE_CENTRE_RANGE` | 0.5, 150 s, (600, 1200) |
| | `SHIFT_RANGE` | NS 1.3→0.7, EW 0.7→1.3 |
| Baseline | `BASELINE_GREENS` | `[30, 15, 30, 15]` (cycle 106 s) |
| Cost | weights | 0.40 / 0.20 / 0.10 / 0.10 / 0.20 |
| | scales | wait 30 s, queue 20 veh, max queue 30 veh, max vehicle wait 180 s, unserved 0.10 |
| Scenarios | train / val / pred_train / test sizes | 18 / 9 / 63 / 60 |
| | seeds | 1000–1017 / 2000–2008 / 3000–3062 / 9000–9059 |
| GA | population / generations | 40 / 40 |
| | tournament / elites | 3 / 2 |
| | crossover probability / BLX α | 0.9 / 0.3 |
| | gene mutation probability / σ fraction | 0.15 / 0.10 |
| | bounds | `C`: [60, 140], `w`: [0.1, 1.0] |
| | run seeds | 11, 22, 33 |
| GP | population / generations | 50 / 25 |
| | tournament / elites | 5 / 2 |
| | crossover / mutation / reproduction | 0.80 / 0.15 / 0.05 |
| | init depth / max depth / max nodes | 2–4 / 6 / 35 |
| | parsimony / rejected-rate weight | 0.002 per node / 0.20 |
| | decision interval | 5 s |
| | ERC range | [−10, 10] |
| | run seeds | 101, 202, 303 |
| Prediction | horizon / sample step | 60 s / 5 s |
| | windows | 30, 60, 120, 300 s |
| | evaluation rows | `t ≥ 300` |
| | `GroupKFold` splits | 5 |
| | sklearn `random_state` | 42 |
| Quick preset | scenario subsets | 4 train, 3 val, 12 test (3 levels × 4 patterns × 1 seed), 9 pred_train |
| | GA | population 8, generations 4, one seed |
| | GP | population 10, generations 3, one seed |

---

## 17. Appendix B: Calibration Sanity Check

The author of this blueprint ran a throwaway prototype of the simulator rules in Section 4 (not part of the deliverables) to check that the design is sound before writing it down. These are **expected orders of magnitude for validating the implementation in Batch 1**, **not project results**, and MUST NOT be reported as results.

Fixed-time baseline 30/15/30/15, average over several scenarios (mean of `avg_wait` in seconds):

| Level | Expected `avg_wait` range for the baseline |
|---|---|
| low | about 30–50 s |
| medium | about 40–65 s |
| high | about 80–140 s (higher for `surge` and `heavy_left`) |

Further qualitative expectations from the prototype that Codex's implementation should reproduce roughly:

* The baseline degrades monotonically from low to medium to high demand.
* Episodes of fixed-time control take on the order of 10 ms.
* A naive "serve the longest queue" rule with no switching penalty improves waiting at low and medium demand but gets **worse** than the baseline at high demand because every switch costs about 6 s of lost time (4 s clearance + 2 s start-up). This is the central trade-off that GA and GP have to learn, and it is why `CUR` and `CG` are in the terminal set.

If the implementation is far outside these ranges (more than about 40% off), first suspect an implementation bug (queue entry time, clearance handling, discharge credit) and check against the hand-computed test cases. Do not change demand levels or timing constants to match these numbers without recording the change in `docs/DESIGN_DECISIONS.md`.

---

*End of blueprint.*
