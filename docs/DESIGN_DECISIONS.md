# Design Decisions

This document records why the project uses its current scope and methods. Numerical settings are defined in `traffic/config.py`; this file explains the project-level choices without presenting calibration notes as experimental results.

## Scope and simulator

- **One four-way, eight-lane intersection with four protected phases.** This keeps the control problem small enough to compare and explain several learning approaches while retaining competing movements and phase-switching costs.
- **A deterministic, discrete-time custom simulator.** It supports repeatable common-random-number comparisons and fast evolutionary search. It omits car-following, lane changes, pedestrians, network spillback, and sensor noise, so results are not a substitute for SUMO or field validation.
- **Explicit approach, crossing, clearance, and startup-loss timing.** Vehicles join queues after approach delay; movements discharge subject to lane saturation; signal transitions impose yellow/all-red and startup losses. The assumptions are centralized in configuration and simulator code.
- **Demand regimes include ordinary and shifted/surge patterns, plus test-only `heavy_left`.** The held-out pattern probes distribution shift. Test scenarios are not used to choose controllers or prediction models.

## Methods

- **Fixed-time baseline:** the configured `[30, 15, 30, 15]` green plan provides a transparent reference. A persistence predictor is also retained as a low-complexity forecasting reference.
- **Genetic algorithm:** a bounded real-valued chromosome encodes two five-gene timing plans, one for each half of the simulation. This matches the numeric timing-plan search space. Tournament selection, BLX-α crossover, Gaussian mutation, elites, and a repair/decoder provide bounded candidates.
- **Genetic programming:** an expression tree scores each phase from queue, waiting, recent demand, time, and current-phase observations. Protected operators prevent invalid arithmetic; depth and node limits constrain cost and bloat. Parsimony and rejected-action penalties are included in fitness.
- **Prediction ensemble:** Random Forest, HistGradientBoosting, and Ridge represent tree, boosting, and linear families. A non-negative stacking model combines scenario-grouped out-of-fold predictions. Rolling features use only arrivals strictly before the feature timestamp; validation selects the individual comparator. Predictions are supplied to the GP controller through the same forecast interface.
- **Common evaluation protocol:** training searches candidates, validation selects a champion, and independent test scenarios estimate final performance. All controller variants are evaluated on the same seeded scenarios. Paired statistics reflect this pairing; p-values are not treated as effect sizes or proof of practical value.

## Objective and limits

The shared cost combines normalized waiting, queue, maximum-queue, maximum-wait, and unserved-vehicle terms. This exposes the trade-off between delay, congestion, starvation, and demand completion rather than optimizing throughput alone. The configured weights and scales are modelling choices, not externally calibrated traffic-policy values.

`MAX_RED` is a GP request threshold. At the same time, the simulator's `MAX_GREEN` override forces the next phase in cyclic order. If both conditions become due together, the simulator override wins. This is deliberate and covered by boundary tests; `MAX_RED` is not an independent hard service deadline.

The main validity limits are synthetic demand, one intersection, simplified queue/discharge dynamics, protected phases only, assumed saturation rates and objective weights, and no hardware-independent runtime claim. A subsequent study should validate in SUMO and with real or calibrated traffic data, consider multi-intersection coordination, and evaluate sensitivity to objective weights and demand shift.

## Reference verification before submission

The bibliography in the README and report outline is a candidate list derived from the project blueprint. The student should check author names, titles, publication details, and source relevance against the original publications before submission. Streamlit and package versions should be reported from the final `run_manifest.json`.
