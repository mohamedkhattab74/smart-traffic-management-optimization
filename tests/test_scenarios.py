import numpy as np

from traffic.scenarios import all_scenarios, generate_arrivals, make_scenarios


def test_scenario_set_sizes_and_independence():
    sets = all_scenarios()
    assert {key: len(value) for key, value in sets.items()} == {
        "train": 18, "val": 9, "pred_train": 63, "test": 60
    }
    seeds = [s.seed for group in sets.values() for s in group]
    assert len(seeds) == len(set(seeds))
    assert all(s.pattern != "heavy_left" for name in ("train", "val", "pred_train") for s in sets[name])
    assert sum(s.pattern == "heavy_left" for s in sets["test"]) == 15


def test_arrival_generation_is_deterministic_and_shaped():
    scenario = make_scenarios("train")[0]
    first = generate_arrivals(scenario)
    second = generate_arrivals(scenario)
    assert first.shape == (8, 1800)
    assert first.dtype == np.int16
    assert np.array_equal(first, second)
    assert not first.flags.writeable


def test_mean_demand_increases_by_level():
    totals = {}
    for level in ("low", "medium", "high"):
        scenarios = [s for s in make_scenarios("train") if s.level == level]
        totals[level] = np.mean([generate_arrivals(s).sum() for s in scenarios])
    assert totals["low"] < totals["medium"] < totals["high"]


def test_heavy_left_split_and_shift_direction():
    test_scenario = next(s for s in make_scenarios("test") if s.pattern == "heavy_left" and s.level == "high")
    counts = generate_arrivals(test_scenario)
    left = counts[[1, 3, 5, 7]].sum()
    total = counts.sum()
    assert abs(left / total - 0.35) < 0.05
    shifted = next(s for s in make_scenarios("train") if s.pattern == "shift" and s.level == "medium")
    values = generate_arrivals(shifted)
    ns_first = values[[0, 1, 4, 5], :900].sum()
    ew_first = values[[2, 3, 6, 7], :900].sum()
    ns_second = values[[0, 1, 4, 5], 900:].sum()
    ew_second = values[[2, 3, 6, 7], 900:].sum()
    assert ns_first / (ns_first + ew_first) > ns_second / (ns_second + ew_second)
