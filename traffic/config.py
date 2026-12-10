"""Central, reproducible configuration for the traffic experiments."""

from dataclasses import asdict, dataclass

HORIZON = 1800
DT = 1
APPROACH_TIME = 10
CROSSING_TIME = 3
YELLOW = 3
ALL_RED = 1
CLEARANCE_TIME = YELLOW + ALL_RED
STARTUP_LOST = 2
MIN_GREEN = 8
MAX_GREEN = 60
MAX_RED = 120
SAT_T = 0.5
SAT_L = 0.4
PHASE_LANES = ((0, 4), (1, 5), (2, 6), (3, 7))
PHASE_SWITCH_TIME = 900
LEVEL_FLOW = {"low": 250.0, "medium": 400.0, "high": 550.0}
LEFT_SHARE = 0.20
LEFT_SHARE_HEAVY = 0.35
JITTER_RANGE = (0.9, 1.1)
RHO_RANGE = (0.7, 1.3)
SURGE_AMPLITUDE = 0.5
SURGE_SIGMA = 150.0
SURGE_CENTRE_RANGE = (600.0, 1200.0)
BASELINE_GREENS = (30, 15, 30, 15)
COST_WEIGHTS = (0.40, 0.20, 0.10, 0.10, 0.20)
COST_SCALES = (30.0, 20.0, 30.0, 180.0, 0.10)
SET_SEEDS = {
    "train": range(1000, 1018),
    "val": range(2000, 2009),
    "pred_train": range(3000, 3063),
    "test": range(9000, 9060),
}
GA_RUN_SEEDS = (11, 22, 33)
GP_RUN_SEEDS = (101, 202, 303)
SKLEARN_RANDOM_STATE = 42


@dataclass(frozen=True)
class SimConfig:
    horizon: int = HORIZON
    approach_time: int = APPROACH_TIME
    crossing_time: int = CROSSING_TIME
    clearance_time: int = CLEARANCE_TIME
    startup_lost: int = STARTUP_LOST
    min_green: int = MIN_GREEN
    max_green: int = MAX_GREEN
    max_red: int = MAX_RED
    sat_t: float = SAT_T
    sat_l: float = SAT_L
    phase_lanes: tuple = PHASE_LANES


@dataclass(frozen=True)
class GAConfig:
    population: int = 40
    generations: int = 40
    tournament: int = 3
    elites: int = 2
    crossover_probability: float = 0.9
    blx_alpha: float = 0.3
    mutation_probability: float = 0.15
    mutation_sigma_fraction: float = 0.10
    bounds: tuple = ((60.0, 140.0), (0.1, 1.0))


@dataclass(frozen=True)
class GPConfig:
    population: int = 50
    generations: int = 25
    tournament: int = 5
    elites: int = 2
    crossover_probability: float = 0.80
    mutation_probability: float = 0.15
    reproduction_probability: float = 0.05
    initial_depth: tuple = (2, 4)
    max_depth: int = 6
    max_nodes: int = 35
    parsimony: float = 0.002
    rejected_rate_weight: float = 0.20
    decision_interval: int = 5
    erc_range: tuple = (-10.0, 10.0)


@dataclass(frozen=True)
class PredConfig:
    horizon: int = 60
    sample_step: int = 5
    windows: tuple = (30, 60, 120, 300)
    eval_start: int = 300
    group_splits: int = 5
    random_state: int = SKLEARN_RANDOM_STATE


QUICK = {
    "train": 4,
    "val": 3,
    "pred_train": 9,
    "test": 12,
    "ga_population": 8,
    "ga_generations": 4,
    "gp_population": 10,
    "gp_generations": 3,
}


def config_dict() -> dict:
    """Return a JSON-serialisable dump of all project settings."""
    return {
        "simulation": asdict(SimConfig()),
        "ga": asdict(GAConfig()),
        "gp": asdict(GPConfig()),
        "prediction": asdict(PredConfig()),
        "quick": QUICK,
        "seeds": {
            "train": list(SET_SEEDS["train"]),
            "val": list(SET_SEEDS["val"]),
            "pred_train": list(SET_SEEDS["pred_train"]),
            "test": list(SET_SEEDS["test"]),
            "ga_runs": list(GA_RUN_SEEDS),
            "gp_runs": list(GP_RUN_SEEDS),
        },
    }
