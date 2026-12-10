"""Hand-written real-coded genetic algorithm for time-of-day signal plans."""

from __future__ import annotations

import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable

import pandas as pd

from . import config
from .controllers import FixedTimeController
from .scenarios import Scenario
from .simulator import run_episode

Genome = tuple[float, ...]
Plan = tuple[int, int, int, int]
ScenarioItem = tuple[Scenario, object]


def decode_plan(genes: Iterable[float]) -> Plan:
    """Decode one five-gene cycle and repair greens to the feasible total."""
    values = tuple(float(x) for x in genes)
    if len(values) != 5:
        raise ValueError("a signal plan requires cycle length and four weights")
    if not all(pd.notna(value) and abs(value) < float("inf") for value in values):
        raise ValueError("genome values must be finite")
    cycle = int(round(min(140.0, max(60.0, values[0]))))
    weights = [min(1.0, max(0.1, value)) for value in values[1:]]
    green_total = cycle - 4 * config.CLEARANCE_TIME
    raw = [green_total * weight / sum(weights) for weight in weights]
    greens = [min(config.MAX_GREEN, max(config.MIN_GREEN, int(round(value)))) for value in raw]
    diff = green_total - sum(greens)
    while diff != 0:
        if diff > 0:
            eligible = [i for i, value in enumerate(greens) if value < config.MAX_GREEN]
            if not eligible:
                raise RuntimeError("green repair cannot distribute the remaining cycle time")
            chosen = max(eligible, key=lambda i: (raw[i] - greens[i], -i))
            greens[chosen] += 1
            diff -= 1
        else:
            eligible = [i for i, value in enumerate(greens) if value > config.MIN_GREEN]
            if not eligible:
                raise RuntimeError("green repair cannot remove the excess cycle time")
            chosen = max(eligible, key=lambda i: (greens[i] - raw[i], -i))
            greens[chosen] -= 1
            diff += 1
    result = tuple(greens)
    if sum(result) + 4 * config.CLEARANCE_TIME != cycle:
        raise RuntimeError("repaired green plan has an inconsistent cycle")
    return result  # type: ignore[return-value]


def decode(genome: Genome) -> tuple[Plan, Plan]:
    """Decode the ten-gene chromosome into early and late plans."""
    if len(genome) != 10:
        raise ValueError("GA chromosome must contain ten genes")
    return decode_plan(genome[:5]), decode_plan(genome[5:])


def _episode_cost_task(task: tuple[Plan, Plan, int, object]) -> float:
    """Picklable worker used identically by serial and process-pool evaluation."""
    plan_a, plan_b, switch_time, arrivals = task
    controller = FixedTimeController(plan_a, plan_b, switch_time)
    metrics, _ = run_episode(controller, arrivals)
    return float(metrics["cost"])


@dataclass
class GARun:
    seed: int
    genome: Genome
    plan_a: Plan
    plan_b: Plan
    train_cost: float
    validation_cost: float
    fitness_evaluation_calls: int
    unique_fitness_evaluations: int
    training_simulation_episodes: int
    validation_simulation_episodes: int
    runtime_s: float
    history: list[dict]


def _random_genome(rng: random.Random, ga_config: config.GAConfig) -> Genome:
    genes = []
    for plan_ix in range(2):
        cycle_bounds, weight_bounds = ga_config.bounds
        genes.append(rng.uniform(*cycle_bounds))
        genes.extend(rng.uniform(*weight_bounds) for _ in range(4))
    return tuple(genes)


def _tournament(population: list[Genome], fitnesses: list[float], rng: random.Random, size: int) -> Genome:
    indices = [rng.randrange(len(population)) for _ in range(size)]
    winner = min(indices, key=lambda i: (fitnesses[i], i))
    return population[winner]


def _crossover(a: Genome, b: Genome, rng: random.Random, ga_config: config.GAConfig) -> tuple[Genome, Genome]:
    if rng.random() >= ga_config.crossover_probability:
        return a, b
    child_a, child_b = [], []
    for ix, (left, right) in enumerate(zip(a, b, strict=True)):
        lo, hi = sorted((left, right))
        span = hi - lo
        x = rng.uniform(lo - ga_config.blx_alpha * span, hi + ga_config.blx_alpha * span)
        y = rng.uniform(lo - ga_config.blx_alpha * span, hi + ga_config.blx_alpha * span)
        bounds = ga_config.bounds[0] if ix % 5 == 0 else ga_config.bounds[1]
        child_a.append(min(bounds[1], max(bounds[0], x)))
        child_b.append(min(bounds[1], max(bounds[0], y)))
    return tuple(child_a), tuple(child_b)


def _mutate(genome: Genome, rng: random.Random, ga_config: config.GAConfig) -> Genome:
    result = []
    for ix, gene in enumerate(genome):
        bounds = ga_config.bounds[0] if ix % 5 == 0 else ga_config.bounds[1]
        if rng.random() < ga_config.mutation_probability:
            gene += rng.gauss(0.0, ga_config.mutation_sigma_fraction * (bounds[1] - bounds[0]))
        result.append(min(bounds[1], max(bounds[0], gene)))
    return tuple(result)


def evolve_run(
    seed: int,
    train_items: list[ScenarioItem],
    validation_items: list[ScenarioItem],
    ga_config: config.GAConfig | None = None,
    workers: int = 1,
) -> GARun:
    """Evolve one seeded GA run; only its supplied train/validation data is used."""
    settings = ga_config or config.GAConfig()
    if workers < 1:
        raise ValueError("workers must be at least one")
    rng = random.Random(seed)
    started = perf_counter()
    cache: dict[tuple[Plan, Plan], float] = {}
    calls = unique = episode_count = 0
    population = [_random_genome(rng, settings) for _ in range(settings.population)]
    history: list[dict] = []

    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        def evaluate(genome: Genome) -> float:
            nonlocal calls, unique, episode_count
            calls += 1
            plans = decode(genome)
            if plans not in cache:
                tasks = [(plans[0], plans[1], config.PHASE_SWITCH_TIME, arrivals) for _, arrivals in train_items]
                if executor is None:
                    costs = list(map(_episode_cost_task, tasks))
                else:
                    costs = list(executor.map(_episode_cost_task, tasks))
                cache[plans] = sum(costs) / len(costs)
                unique += 1
                episode_count += len(costs)
            return cache[plans]

        fitnesses = [evaluate(individual) for individual in population]
        for generation in range(settings.generations + 1):
            best_ix = min(range(len(population)), key=lambda i: (fitnesses[i], i))
            history.append({
                "generation": generation,
                "best_cost": fitnesses[best_ix],
                "mean_cost": sum(fitnesses) / len(fitnesses),
                "worst_cost": max(fitnesses),
                "cumulative_fitness_evaluation_calls": calls,
                "cumulative_unique_fitness_evaluations": unique,
                "cumulative_training_episodes": episode_count,
                "elapsed_s": perf_counter() - started,
            })
            if generation == settings.generations:
                break
            ranked = sorted(range(len(population)), key=lambda i: (fitnesses[i], i))
            next_population = [population[i] for i in ranked[:settings.elites]]
            next_fitnesses = [fitnesses[i] for i in ranked[:settings.elites]]
            while len(next_population) < settings.population:
                parent_a = _tournament(population, fitnesses, rng, settings.tournament)
                parent_b = _tournament(population, fitnesses, rng, settings.tournament)
                children = _crossover(parent_a, parent_b, rng, settings)
                for child in children:
                    if len(next_population) >= settings.population:
                        break
                    mutated = _mutate(child, rng, settings)
                    next_population.append(mutated)
                    next_fitnesses.append(evaluate(mutated))
            population, fitnesses = next_population, next_fitnesses

        best_ix = min(range(len(population)), key=lambda i: (fitnesses[i], i))
        best = population[best_ix]
        plans = decode(best)
        validation_costs = []
        for _, arrivals in validation_items:
            validation_costs.append(_episode_cost_task((plans[0], plans[1], config.PHASE_SWITCH_TIME, arrivals)))
        return GARun(
            seed=seed, genome=best, plan_a=plans[0], plan_b=plans[1], train_cost=fitnesses[best_ix],
            validation_cost=sum(validation_costs) / len(validation_costs),
            fitness_evaluation_calls=calls, unique_fitness_evaluations=unique,
            training_simulation_episodes=episode_count, validation_simulation_episodes=len(validation_costs),
            runtime_s=perf_counter() - started, history=history,
        )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)


def run_ga(
    train_items: list[ScenarioItem],
    validation_items: list[ScenarioItem],
    results_dir: Path,
    quick: bool = False,
    workers: int = 1,
) -> tuple[GARun, list[GARun]]:
    """Run independent GA seeds, write convergence logs, and select by validation."""
    settings = config.GAConfig(
        population=config.QUICK["ga_population"], generations=config.QUICK["ga_generations"]
    ) if quick else config.GAConfig()
    seeds = config.GA_RUN_SEEDS[:1] if quick else config.GA_RUN_SEEDS
    runs = []
    results_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        run = evolve_run(seed, train_items, validation_items, settings, workers)
        runs.append(run)
        pd.DataFrame(run.history).to_csv(results_dir / f"ga_history_run{seed}.csv", index=False)
    champion = min(runs, key=lambda item: (item.validation_cost, item.seed))
    payload = {
        "champion_seed": champion.seed,
        "genome": list(champion.genome),
        "plan_a": list(champion.plan_a), "plan_b": list(champion.plan_b),
        "cycle_a": sum(champion.plan_a) + 16, "cycle_b": sum(champion.plan_b) + 16,
        "train_cost": champion.train_cost, "validation_cost": champion.validation_cost,
        "fitness_evaluation_calls": sum(run.fitness_evaluation_calls for run in runs),
        "unique_fitness_evaluations": sum(run.unique_fitness_evaluations for run in runs),
        "training_simulation_episodes": sum(run.training_simulation_episodes for run in runs),
        "validation_simulation_episodes": sum(run.validation_simulation_episodes for run in runs),
        "runtime_s": sum(run.runtime_s for run in runs),
        "runs": [asdict(run) for run in runs],
    }
    (results_dir / "ga_best.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return champion, runs
