"""Fixed seeded Poisson demand scenarios and arrival-array generation."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

LEVELS = ("low", "medium", "high")
TRAIN_PATTERNS = ("constant", "shift", "surge")
ALL_PATTERNS = (*TRAIN_PATTERNS, "heavy_left")
SET_NAMES = ("train", "val", "pred_train", "test")


@dataclass(frozen=True)
class Scenario:
    set_name: str
    level: str
    pattern: str
    seed: int
    scenario_id: str


def _scenario_id(set_name: str, level: str, pattern: str, index: int) -> str:
    return f"{set_name}_{level}_{pattern}_{index}"


def make_scenarios(set_name: str) -> list[Scenario]:
    """Build a deterministic scenario list, including unseen heavy-left tests."""
    if set_name not in SET_NAMES:
        raise ValueError(f"Unknown scenario set: {set_name}")
    patterns = ALL_PATTERNS if set_name == "test" else TRAIN_PATTERNS
    seed_values = list(config.SET_SEEDS[set_name])
    per_combo = 5 if set_name == "test" else (7 if set_name == "pred_train" else (2 if set_name == "train" else 1))
    result = []
    seed_ix = 0
    for level in LEVELS:
        for pattern in patterns:
            for ix in range(per_combo):
                seed = seed_values[seed_ix]
                seed_ix += 1
                result.append(Scenario(set_name, level, pattern, seed, _scenario_id(set_name, level, pattern, ix)))
    if seed_ix != len(seed_values):
        raise RuntimeError(f"Scenario seed mapping mismatch for {set_name}")
    return result


def all_scenarios() -> dict[str, list[Scenario]]:
    return {name: make_scenarios(name) for name in SET_NAMES}


def quick_scenarios(set_name: str) -> list[Scenario]:
    """Take a stable prefix of a full set for the quick preset."""
    scenarios = make_scenarios(set_name)
    limit = config.QUICK[set_name]
    if set_name == "test":
        # Preserve load and pattern coverage: one seed from each combination.
        result = []
        for level in LEVELS:
            for pattern in ALL_PATTERNS:
                matches = [s for s in scenarios if s.level == level and s.pattern == pattern]
                result.append(matches[0])
        return result
    return scenarios[:limit]


def _rate_matrix(scenario: Scenario, rng: np.random.Generator) -> tuple[np.ndarray, float, float, float, int | None]:
    jitter = float(rng.uniform(*config.JITTER_RANGE))
    rho = float(rng.uniform(*config.RHO_RANGE))
    axis = int(rng.integers(0, 2)) if scenario.pattern == "surge" else None
    centre = float(rng.uniform(*config.SURGE_CENTRE_RANGE)) if scenario.pattern == "surge" else None
    left_share = config.LEFT_SHARE_HEAVY if scenario.pattern == "heavy_left" else config.LEFT_SHARE
    base = config.LEVEL_FLOW[scenario.level] * jitter / 3600.0
    t = np.arange(config.HORIZON, dtype=float)
    ns = np.ones(config.HORIZON)
    ew = np.ones(config.HORIZON)
    if scenario.pattern == "shift":
        ns = 1.3 - 0.6 * t / config.HORIZON
        ew = 0.7 + 0.6 * t / config.HORIZON
    elif scenario.pattern == "surge":
        multiplier = 1 + config.SURGE_AMPLITUDE * np.exp(-0.5 * ((t - centre) / config.SURGE_SIGMA) ** 2)
        if axis == 0:
            ns = multiplier
        else:
            ew = multiplier
    axis_factors = np.array([rho, 2-rho, rho, 2-rho], dtype=float)
    multipliers = (ns, ew, ns, ew)
    rates = np.empty((8, config.HORIZON), dtype=float)
    for approach in range(4):
        approach_rate = base * axis_factors[approach] * multipliers[approach]
        rates[2*approach] = approach_rate * (1-left_share)
        rates[2*approach+1] = approach_rate * left_share
    return rates, jitter, rho, left_share, axis


@lru_cache(maxsize=256)
def _cached_arrivals(level: str, pattern: str, seed: int) -> tuple[np.ndarray, dict]:
    scenario = Scenario("cache", level, pattern, seed, "cache")
    rng = np.random.default_rng(seed)
    rates, jitter, rho, left_share, axis = _rate_matrix(scenario, rng)
    arrivals = rng.poisson(rates).astype(np.int16)
    metadata = {"jitter": jitter, "rho": rho, "left_share": left_share, "surge_axis": axis}
    arrivals.setflags(write=False)
    return arrivals, metadata


def generate_arrivals(scenario: Scenario) -> np.ndarray:
    """Generate an immutable `(8, 1800)` seeded arrival-count array."""
    if scenario.level not in LEVELS or scenario.pattern not in ALL_PATTERNS:
        raise ValueError("Invalid scenario level or pattern")
    if scenario.pattern == "heavy_left" and scenario.set_name not in ("test", "custom"):
        raise ValueError("heavy_left is reserved for the independent test set")
    return _cached_arrivals(scenario.level, scenario.pattern, scenario.seed)[0]


def expected_rate_matrix(scenario: Scenario) -> np.ndarray:
    """Return the scenario generator's conditional per-lane Poisson rates."""
    rng = np.random.default_rng(scenario.seed)
    rates, *_ = _rate_matrix(scenario, rng)
    return rates


def scenario_metadata(scenario: Scenario) -> dict:
    arrivals, metadata = _cached_arrivals(scenario.level, scenario.pattern, scenario.seed)
    return {**metadata, "n_spawned_total": int(arrivals.sum())}


def write_scenarios_csv(results_dir: Path, quick: bool = False, include_test: bool = False) -> Path:
    rows = []
    for set_name in SET_NAMES:
        if set_name == "test" and not include_test:
            continue
        scenarios = quick_scenarios(set_name) if quick else make_scenarios(set_name)
        for scenario in scenarios:
            rows.append({"scenario_id": scenario.scenario_id, "set": scenario.set_name,
                         "level": scenario.level, "pattern": scenario.pattern,
                         "seed": scenario.seed, **scenario_metadata(scenario)})
    path = results_dir / "scenarios.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
