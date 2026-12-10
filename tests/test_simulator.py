import numpy as np
import pytest

from traffic import config
from traffic.controllers import FixedTimeController
from traffic.simulator import run_episode


class ConstantController:
    decision_interval = 1

    def __init__(self, phase):
        self.phase = phase

    def decide(self, obs):
        return self.phase


class InvalidController:
    decision_interval = 1

    def decide(self, obs):
        return float("nan")


def empty_arrivals():
    return np.zeros((8, config.HORIZON), dtype=np.int16)


def test_one_vehicle_on_initial_green_has_zero_wait_and_13_second_trip():
    arrivals = empty_arrivals()
    arrivals[0, 0] = 1
    metrics, _ = run_episode(FixedTimeController(), arrivals)
    assert metrics["n_spawned"] == 1
    assert metrics["throughput"] == 1
    assert metrics["avg_wait"] == 0
    assert metrics["avg_travel_time"] == 13


def test_zero_demand_has_zero_traffic_cost_and_finite_metrics():
    metrics, _ = run_episode(FixedTimeController(), empty_arrivals())
    assert metrics["cost"] == 0
    assert metrics["n_spawned"] == 0
    for key in ("avg_wait", "wait_p95", "max_vehicle_wait", "avg_queue", "max_queue",
                "total_travel_time_h", "avg_travel_time", "throughput", "unserved_fraction"):
        assert metrics[key] == 0
    assert all(np.isfinite(value) for value in metrics.values())


def test_controller_output_nan_is_ignored_and_counted():
    metrics, _ = run_episode(InvalidController(), empty_arrivals())
    assert metrics["invalid_controller_decisions"] > 0
    assert metrics["invalid_controller_decisions"] == metrics["decisions"]
    assert metrics["decisions"] <= config.HORIZON  # no decisions during clearance
    assert metrics["n_switches"] > 0  # hard max-green override still protects the phase schedule


def test_environment_max_green_overrides_conflicting_controller_request():
    class BoundaryRequester:
        decision_interval = 1

        def __init__(self):
            self.boundary_request = None

        def decide(self, obs):
            if obs.phase == 0 and obs.time_in_phase >= config.MAX_GREEN:
                self.boundary_request = 2
                return 2
            return obs.phase

    controller = BoundaryRequester()
    _, trace = run_episode(controller, empty_arrivals(), record_trace=True)
    assert controller.boundary_request == 2
    assert trace[config.MAX_GREEN]["state"] == "CLEARANCE"
    assert trace[config.MAX_GREEN + config.CLEARANCE_TIME]["phase"] == 1


def test_clearance_has_no_discharge_and_trace_marks_clearance():
    arrivals = empty_arrivals()
    arrivals[2, 0] = 1
    _, trace = run_episode(FixedTimeController(), arrivals, record_trace=True)
    clearance = [row for row in trace if row["state"] == "CLEARANCE"]
    assert len(clearance) > 0
    assert [row["clear_elapsed"] for row in clearance[:4]] == [0, 1, 2, 3]


@pytest.mark.parametrize("bad", [np.zeros((7, 1800)), np.full((8, 1800), np.nan), -np.ones((8, 1800))])
def test_invalid_arrival_input_rejected(bad):
    with pytest.raises(ValueError):
        run_episode(FixedTimeController(), bad)
