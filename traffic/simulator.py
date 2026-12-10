"""Deterministic discrete-time intersection simulator."""

from collections import deque
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from . import config


@dataclass(frozen=True)
class Observation:
    time: int
    phase: int
    time_in_phase: int
    queues: tuple[int, ...]
    head_wait: tuple[float, ...]
    sum_wait: tuple[float, ...]
    approaching: tuple[int, ...]
    since_green: tuple[int, ...]
    pred: tuple[float, ...] | None = None


def _finite_phase(value: Any) -> bool:
    """Accept integer phase IDs only; bools and floats are invalid decisions."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) and 0 <= int(value) < 4


def _validated_arrivals(arrivals: np.ndarray) -> np.ndarray:
    array = np.asarray(arrivals)
    if array.shape != (8, config.HORIZON):
        raise ValueError(f"arrivals must have shape (8, {config.HORIZON}), got {array.shape}")
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError("arrivals must contain only finite numeric counts")
    if np.any(array < 0) or np.any(array != np.floor(array)):
        raise ValueError("arrivals must contain non-negative integer counts")
    if np.any(array > np.iinfo(np.int32).max):
        raise ValueError("arrival count exceeds the supported integer range")
    return array.astype(np.int32, copy=False)


def episode_cost(metrics: dict[str, float]) -> float:
    """Shared normalized episode cost used for all controller comparisons."""
    values = (
        metrics["avg_wait"] / config.COST_SCALES[0],
        metrics["avg_queue"] / config.COST_SCALES[1],
        metrics["max_queue"] / config.COST_SCALES[2],
        metrics["max_vehicle_wait"] / config.COST_SCALES[3],
        metrics["unserved_fraction"] / config.COST_SCALES[4],
    )
    cost = sum(w * value for w, value in zip(config.COST_WEIGHTS, values, strict=True))
    if not isfinite(cost):
        raise ValueError("episode cost must be finite")
    return float(cost)


def _observation(
    t: int,
    phase: int,
    time_in_phase: int,
    queues: list[deque[int]],
    queue_spawn_sums: list[int],
    arrivals: np.ndarray,
    last_green_end: list[int | None],
    pred: np.ndarray | None,
) -> Observation:
    queue_lengths = tuple(len(q) for q in queues)
    head_wait = tuple(float(t - (q[0] + config.APPROACH_TIME)) if q else 0.0 for q in queues)
    queue_time = t - config.APPROACH_TIME
    sum_wait = tuple(float(len(q) * queue_time - queue_spawn_sums[lane]) for lane, q in enumerate(queues))
    start = max(0, t - config.APPROACH_TIME + 1)
    approaching = tuple(int(arrivals[lane, start:t + 1].sum()) for lane in range(8))
    since_green = tuple(
        0 if p == phase else (t if last_green_end[p] is None else max(0, t - last_green_end[p]))
        for p in range(4)
    )
    pred_tuple = None if pred is None else tuple(float(x) for x in pred)
    return Observation(t, phase, time_in_phase, queue_lengths, head_wait, sum_wait, approaching, since_green, pred_tuple)


def run_episode(
    controller: Any,
    scenario_data: np.ndarray,
    record_trace: bool = False,
    prediction: np.ndarray | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]] | None]:
    """Run one fixed-arrival episode and return metrics plus an optional trace."""
    arrivals = _validated_arrivals(scenario_data)
    if prediction is not None:
        prediction = np.asarray(prediction, dtype=float)
        expected = (349, 4)
        if prediction.shape != expected or not np.isfinite(prediction).all() or np.any(prediction < 0):
            raise ValueError(f"prediction cache must be finite, non-negative and shaped {expected}")
    interval = int(getattr(controller, "decision_interval", 1))
    if interval <= 0:
        raise ValueError("controller.decision_interval must be a positive integer")
    reset = getattr(controller, "reset", None)
    if reset is not None:
        reset(None)

    started = perf_counter()
    queues: list[deque[int]] = [deque() for _ in range(8)]
    queue_spawn_sums = [0] * 8
    sat = [config.SAT_T if lane % 2 == 0 else config.SAT_L for lane in range(8)]
    credit = [0.0] * 8
    for lane in config.PHASE_LANES[0]:
        credit[lane] = 1.0 - sat[lane]

    phase = 0
    state = "GREEN"
    time_in_phase = 0
    clear_elapsed = 0
    next_phase: int | None = None
    last_green_end: list[int | None] = [None] * 4
    decisions = rejected = invalid = switches = discharged = 0
    total_queue_sum = max_queue = 0
    waits: list[float] = []
    travels: list[float] = []
    trace: list[dict[str, Any]] | None = [] if record_trace else None
    n_spawned = int(arrivals.sum())

    for t in range(config.HORIZON):
        observation_for_trace: Observation | None = None
        step_waits: list[float] = []
        if t >= config.APPROACH_TIME:
            spawn_time = t - config.APPROACH_TIME
            for lane in range(8):
                count = int(arrivals[lane, spawn_time])
                if count:
                    queues[lane].extend([spawn_time] * count)
                    queue_spawn_sums[lane] += spawn_time * count

        current_pred = None
        if prediction is not None:
            current_pred = prediction[min(t // 5, 348)]
        if state == "GREEN" and (t % interval == 0 or time_in_phase >= config.MAX_GREEN):
            obs = _observation(t, phase, time_in_phase, queues, queue_spawn_sums, arrivals, last_green_end, current_pred)
            observation_for_trace = obs
            requested = controller.decide(obs)
            decisions += 1
            if not _finite_phase(requested):
                invalid += 1
                requested = phase
            else:
                requested = int(requested)
            if time_in_phase >= config.MAX_GREEN:
                requested = (phase + 1) % 4
            if requested != phase:
                if time_in_phase >= config.MIN_GREEN:
                    state = "CLEARANCE"
                    clear_elapsed = 0
                    next_phase = requested
                    last_green_end[phase] = t
                    switches += 1
                else:
                    rejected += 1

        frame_phase = phase
        frame_state = state
        frame_clear_elapsed = clear_elapsed if state == "CLEARANCE" else -1
        if state == "GREEN":
            if time_in_phase >= config.STARTUP_LOST:
                for lane in config.PHASE_LANES[phase]:
                    credit[lane] += sat[lane]
                    while credit[lane] >= 1.0 and queues[lane]:
                        spawn = queues[lane].popleft()
                        queue_spawn_sums[lane] -= spawn
                        waits.append(float(t - (spawn + config.APPROACH_TIME)))
                        step_waits.append(float(t - (spawn + config.APPROACH_TIME)))
                        travels.append(float(min(t + config.CROSSING_TIME, config.HORIZON) - spawn))
                        discharged += 1
                        credit[lane] -= 1.0
                    if not queues[lane]:
                        credit[lane] = min(credit[lane], 1.0)
            time_in_phase += 1
        else:
            clear_elapsed += 1
            if clear_elapsed >= config.CLEARANCE_TIME:
                state = "GREEN"
                phase = int(next_phase)
                time_in_phase = 0
                next_phase = None
                for lane in config.PHASE_LANES[phase]:
                    credit[lane] = 1.0 - sat[lane]

        queue_lengths = [len(q) for q in queues]
        total_queue = sum(queue_lengths)
        total_queue_sum += total_queue
        max_queue = max(max_queue, *queue_lengths)
        if trace is not None:
            row: dict[str, Any] = {
                "t": t,
                "phase": frame_phase,
                "state": frame_state,
                "clear_elapsed": frame_clear_elapsed,
                "clear_left": max(0, config.CLEARANCE_TIME - frame_clear_elapsed - 1) if frame_clear_elapsed >= 0 else 0,
                "decision": observation_for_trace is not None,
                "discharged_waits": json.dumps(step_waits, separators=(",", ":")),
            }
            row.update({f"queue_{i}": queue_lengths[i] for i in range(8)})
            row.update({f"approaching_{i}": int(arrivals[i, max(0, t-config.APPROACH_TIME+1):t+1].sum()) for i in range(8)})
            row.update({f"pred_{i}": float(current_pred[i]) if current_pred is not None else np.nan for i in range(4)})
            if observation_for_trace is not None:
                row["obs_time_in_phase"] = observation_for_trace.time_in_phase
                row.update({f"obs_queue_{i}": observation_for_trace.queues[i] for i in range(8)})
                row.update({f"obs_head_wait_{i}": observation_for_trace.head_wait[i] for i in range(8)})
                row.update({f"obs_sum_wait_{i}": observation_for_trace.sum_wait[i] for i in range(8)})
                row.update({f"obs_approaching_{i}": observation_for_trace.approaching[i] for i in range(8)})
                row.update({f"obs_since_green_{i}": observation_for_trace.since_green[i] for i in range(4)})
                row.update({f"obs_pred_{i}": observation_for_trace.pred[i] if observation_for_trace.pred is not None else np.nan for i in range(4)})
            trace.append(row)

    for lane, queue in enumerate(queues):
        for spawn in queue:
            waits.append(float(max(0, config.HORIZON - (spawn + config.APPROACH_TIME))))
            travels.append(float(config.HORIZON - spawn))
    for lane in range(8):
        for spawn_time in range(max(0, config.HORIZON - config.APPROACH_TIME), config.HORIZON):
            count = int(arrivals[lane, spawn_time])
            if count:
                waits.extend([0.0] * count)
                travels.extend([float(config.HORIZON - spawn_time)] * count)

    avg_wait = float(np.mean(waits)) if waits else 0.0
    avg_travel = float(np.mean(travels)) if travels else 0.0
    max_wait = float(max(waits)) if waits else 0.0
    rejected_rate = float(rejected / decisions) if decisions else 0.0
    metrics: dict[str, float] = {
        "avg_wait": avg_wait,
        "wait_p95": float(np.percentile(waits, 95)) if waits else 0.0,
        "max_vehicle_wait": max_wait,
        "avg_queue": float(total_queue_sum / config.HORIZON),
        "avg_queue_per_lane": float(total_queue_sum / (config.HORIZON * 8)),
        "max_queue": float(max_queue),
        "total_travel_time_h": float(sum(travels) / 3600.0),
        "avg_travel_time": avg_travel,
        "throughput": float(discharged),
        "throughput_veh_per_h": float(discharged * 3600.0 / config.HORIZON),
        "unserved_fraction": float(1.0 - discharged / n_spawned) if n_spawned else 0.0,
        "n_spawned": float(n_spawned),
        "decisions": float(decisions),
        "n_switches": float(switches),
        "rejected_requests": float(rejected),
        "invalid_controller_decisions": float(invalid),
        "rejected_rate": rejected_rate,
    }
    metrics["cost"] = episode_cost(metrics)
    metrics["runtime_s"] = float(perf_counter() - started)
    if not all(isfinite(value) for value in metrics.values()):
        raise RuntimeError("simulator produced a non-finite metric")
    return metrics, trace
