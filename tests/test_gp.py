import random

import numpy as np

from traffic import config
from traffic.controllers import GPController
from traffic.gp import (
    _initial_population, _valid, compile_tree, crossover, fitness_value, from_json,
    interpret, mutate, node_count, random_tree, to_json, tree_depth,
)
from traffic.scenarios import generate_arrivals, make_scenarios
from traffic.simulator import Observation, run_episode


def test_initial_and_offspring_trees_respect_size_limits():
    settings = config.GPConfig(population=500)
    rng = random.Random(103)
    population = _initial_population(rng, settings, use_pred=False)
    assert len(population) == 500
    assert all(_valid(tree, settings) for tree in population)
    for _ in range(250):
        a = random_tree(rng, 4, "grow", False)
        b = random_tree(rng, 4, "grow", False)
        child_a, child_b = crossover(a, b, rng, settings)
        child = mutate(child_a, rng, settings, False)
        assert _valid(child_a, settings) and _valid(child_b, settings) and _valid(child, settings)


def test_compiled_function_matches_recursive_interpreter():
    rng = random.Random(61)
    terminals = ("Q", "QMAX", "HW", "AW", "AP", "SG", "CG", "CUR", "QO", "PA")
    for _ in range(200):
        tree = random_tree(rng, rng.randint(1, 5), "grow", use_pred=True)
        values = {name: rng.uniform(-100, 100) for name in terminals}
        assert compile_tree(tree)(values) == interpret(tree, values)


def test_json_roundtrip_and_fitness_decomposition():
    tree = ("add", ("term", "Q"), ("const", 2.5))
    assert from_json(to_json(tree)) == tree
    settings = config.GPConfig()
    assert fitness_value(0.8, 0.25, 5, settings) == 0.8 + 0.2 * 0.25 + 0.002 * 5
    assert node_count(tree) == 3 and tree_depth(tree) == 2


def test_controller_ties_max_green_and_max_red_guard():
    constant = lambda values: 1.0
    controller = GPController(("const", 1.0), program=constant)
    base = Observation(10, 0, 4, (0,) * 8, (0.0,) * 8, (0.0,) * 8,
                       (0,) * 8, (0, 10, 20, 30))
    assert controller.decide(base) == 0
    assert controller.decide(Observation(60, 2, 60, base.queues, base.head_wait, base.sum_wait,
                                         base.approaching, base.since_green)) == 3
    overdue = Observation(200, 0, 10, base.queues, base.head_wait, base.sum_wait,
                          base.approaching, (0, 130, 150, 140))
    assert controller.decide(overdue) == 2


def test_max_red_request_at_max_green_boundary_is_overridden_by_cyclic_rotation():
    controller = GPController(("const", 1.0), program=lambda values: 1.0)
    boundary = Observation(
        120, 0, config.MAX_GREEN, (0,) * 8, (0.0,) * 8, (0.0,) * 8,
        (0,) * 8, (0, 80, config.MAX_RED, 30),
    )
    # GP gives MAX_RED precedence over its own max-green fallback and asks for P2.
    assert controller.decide(boundary) == 2


def test_constant_gp_and_environment_rotation_eventually_serve_every_phase():
    arrivals = np.zeros((8, config.HORIZON), dtype=np.int16)
    controller = GPController(("const", 1.0), program=lambda values: 1.0)
    _, trace = run_episode(controller, arrivals, record_trace=True)
    green_phases = {row["phase"] for row in trace if row["state"] == "GREEN"}
    assert green_phases == {0, 1, 2, 3}


def test_gp_use_pred_rejects_missing_prediction():
    controller = GPController(("term", "PA"), use_pred=True, program=lambda values: values["PA"])
    obs = Observation(0, 0, 0, (0,) * 8, (0.0,) * 8, (0.0,) * 8, (0,) * 8, (0,) * 4)
    from traffic.controllers import phase_terminals
    import pytest
    with pytest.raises(ValueError, match="requires obs.pred"):
        phase_terminals(obs, 0, use_pred=True)


def test_gp_run_is_reproducible_and_worker_independent():
    from traffic.gp import evolve_run
    train_scenario = make_scenarios("train")[0]
    val_scenario = make_scenarios("val")[0]
    train = [(train_scenario, generate_arrivals(train_scenario), None)]
    val = [(val_scenario, generate_arrivals(val_scenario), None)]
    settings = config.GPConfig(population=6, generations=1, tournament=3)
    serial = evolve_run(101, train, val, settings, workers=1)
    parallel = evolve_run(101, train, val, settings, workers=2)
    assert serial.tree == parallel.tree
    assert serial.history[-1]["best_fitness"] == parallel.history[-1]["best_fitness"]
    assert serial.fitness_evaluation_calls == 6 + 1 * (6 - 2)
