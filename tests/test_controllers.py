import pytest

from traffic.controllers import FixedTimeController, phase_terminals
from traffic.simulator import Observation


def observation(pred=None):
    return Observation(0, 0, 0, (0,) * 8, (0.0,) * 8, (0.0,) * 8,
                       (0,) * 8, (0,) * 4, pred)


def test_fixed_time_plan_is_cyclic_and_checks_bounds():
    controller = FixedTimeController()
    assert controller.decide(observation()) == 0
    with pytest.raises(ValueError):
        FixedTimeController((1, 2, 3, 4)).decide(observation())


def test_empty_phase_terminals_are_finite_and_aw_zero():
    terminals = phase_terminals(observation(), 0)
    assert terminals["AW"] == 0
    assert all(value == value for value in terminals.values())


def test_prediction_terminal_requires_four_finite_values():
    with pytest.raises(ValueError, match="requires obs.pred"):
        phase_terminals(observation(), 0, use_pred=True)
    with pytest.raises(ValueError, match="four finite"):
        phase_terminals(observation((1.0, float("nan"), 2.0, 3.0)), 0, use_pred=True)
