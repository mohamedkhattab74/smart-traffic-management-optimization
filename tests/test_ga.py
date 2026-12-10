import random

from traffic import config
from traffic.ga import _crossover, _mutate, decode, decode_plan, evolve_run
from traffic.scenarios import make_scenarios, generate_arrivals


def test_decode_repairs_random_genomes_to_exact_feasible_cycles():
    rng = random.Random(917)
    ga = config.GAConfig()
    for _ in range(1000):
        genome = []
        for i in range(10):
            bounds = ga.bounds[0] if i % 5 == 0 else ga.bounds[1]
            genome.append(rng.uniform(*bounds))
        plans = decode(tuple(genome))
        for plan, cycle_gene in ((plans[0], genome[0]), (plans[1], genome[5])):
            assert all(config.MIN_GREEN <= green <= config.MAX_GREEN for green in plan)
            assert sum(plan) + 16 == round(cycle_gene)
            assert 60 <= sum(plan) + 16 <= 140
    assert decode_plan((60, 0.1, 0.1, 0.1, 0.1)) == decode_plan((60, 0.1, 0.1, 0.1, 0.1))


def test_operators_respect_bounds_and_zero_probability_is_identity():
    ga = config.GAConfig(crossover_probability=0, mutation_probability=0)
    a = tuple([100, 0.5, 0.5, 0.5, 0.5] * 2)
    b = tuple([120, 0.8, 0.4, 0.3, 0.9] * 2)
    rng = random.Random(41)
    assert _crossover(a, b, rng, ga) == (a, b)
    assert _mutate(a, rng, ga) == a

    ga = config.GAConfig()
    child_a, child_b = _crossover(a, b, rng, ga)
    for child in (child_a, child_b, _mutate(child_a, rng, ga)):
        assert all((60 <= x <= 140) if i % 5 == 0 else (0.1 <= x <= 1.0) for i, x in enumerate(child))


def test_run_reproducibility_accounting_and_elitism():
    train = make_scenarios("train")[:2]
    val = make_scenarios("val")[:1]
    train_items = [(s, generate_arrivals(s)) for s in train]
    val_items = [(s, generate_arrivals(s)) for s in val]
    settings = config.GAConfig(population=8, generations=4)
    one = evolve_run(11, train_items, val_items, settings)
    two = evolve_run(11, train_items, val_items, settings)
    assert one.genome == two.genome
    assert [h["best_cost"] for h in one.history] == [h["best_cost"] for h in two.history]
    assert one.fitness_evaluation_calls == 8 + 4 * (8 - 2)
    assert one.training_simulation_episodes <= one.unique_fitness_evaluations * len(train_items)
    assert all(a["best_cost"] >= b["best_cost"] for a, b in zip(one.history, one.history[1:]))
    assert one.history[-1]["best_cost"] <= one.history[0]["best_cost"]


def test_one_and_two_workers_produce_identical_evolution():
    train = make_scenarios("train")[:1]
    val = make_scenarios("val")[:1]
    train_items = [(s, generate_arrivals(s)) for s in train]
    val_items = [(s, generate_arrivals(s)) for s in val]
    settings = config.GAConfig(population=6, generations=1)
    serial = evolve_run(22, train_items, val_items, settings, workers=1)
    parallel = evolve_run(22, train_items, val_items, settings, workers=2)
    assert serial.genome == parallel.genome
    assert serial.history[-1]["best_cost"] == parallel.history[-1]["best_cost"]
