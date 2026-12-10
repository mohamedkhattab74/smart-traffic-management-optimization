"""Fixed-time and GP controller adapters."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from . import config
from .simulator import Observation


@dataclass
class FixedTimeController:
    """Cyclic fixed-time plan, optionally changing plans at a time boundary."""

    plan_a: tuple[int, ...] = config.BASELINE_GREENS
    plan_b: tuple[int, ...] | None = None
    switch_time: int = config.PHASE_SWITCH_TIME
    decision_interval: int = 1
    name: str = "fixed_time"

    def reset(self, scenario: Any = None) -> None:
        return None

    def decide(self, obs: Observation) -> int:
        plan = self.plan_b if self.plan_b is not None and obs.time >= self.switch_time else self.plan_a
        if len(plan) != 4 or any(not config.MIN_GREEN <= int(g) <= config.MAX_GREEN for g in plan):
            raise ValueError("fixed-time plan must have four greens within configured bounds")
        return (obs.phase + 1) % 4 if obs.time_in_phase >= plan[obs.phase] else obs.phase


def phase_terminals(obs: Observation, phase: int, use_pred: bool = False) -> dict[str, float]:
    """Build the normalized-to-definition traffic terminal mapping for one phase."""
    if not 0 <= phase < 4:
        raise ValueError("phase must be in 0..3")
    a, b = config.PHASE_LANES[phase]
    q = obs.queues[a] + obs.queues[b]
    values = {
        "Q": float(q),
        "QMAX": float(max(obs.queues[a], obs.queues[b])),
        "HW": float(max(obs.head_wait[a], obs.head_wait[b])),
        "AW": float((obs.sum_wait[a] + obs.sum_wait[b]) / q) if q else 0.0,
        "AP": float(obs.approaching[a] + obs.approaching[b]),
        "SG": float(min(obs.since_green[phase], 300)),
        "CG": float(obs.time_in_phase if phase == obs.phase else 0),
        "CUR": float(phase == obs.phase),
        "QO": float(sum(obs.queues) - q),
    }
    if use_pred:
        if obs.pred is None:
            raise ValueError("GP + Ensemble requires obs.pred")
        pred = np.asarray(obs.pred, dtype=float)
        if pred.shape != (4,) or not np.isfinite(pred).all() or np.any(pred < 0):
            raise ValueError("obs.pred must contain four finite non-negative phase forecasts")
        values["PA"] = float(pred[phase])
    for key, value in tuple(values.items()):
        if not np.isfinite(value):
            values[key] = 0.0
    return values


class GPController:
    """Evaluate an evolved priority expression for each phase."""

    decision_interval = 5

    def __init__(self, tree: Any, use_pred: bool = False, program: Any = None, name: str = "gp"):
        self.tree = tree
        self.use_pred = use_pred
        self.program = program
        self.name = name

    def reset(self, scenario: Any = None) -> None:
        return None

    def decide(self, obs: Observation) -> int:
        overdue = [p for p in range(4) if p != obs.phase and obs.since_green[p] >= config.MAX_RED]
        if overdue:
            return max(overdue, key=lambda p: (obs.since_green[p], -p))
        if obs.time_in_phase >= config.MAX_GREEN:
            return (obs.phase + 1) % 4
        if self.program is None:
            raise RuntimeError("GPController requires a compiled program")
        scores = []
        for phase in range(4):
            values = phase_terminals(obs, phase, self.use_pred)
            score = self.program(values)
            if not np.isfinite(score):
                score = 0.0
            scores.append(float(np.clip(score, -1e6, 1e6)))
        return max(range(4), key=lambda p: (scores[p], p == obs.phase, -p))
