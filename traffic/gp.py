"""Hand-written, size-limited tree genetic programming for phase-priority rules."""

from __future__ import annotations

import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from . import config
from .controllers import GPController
from .scenarios import Scenario
from .simulator import Observation, run_episode

Tree = tuple
TreeItem = tuple[Scenario, np.ndarray, np.ndarray | None]
ARITIES = {"add": 2, "sub": 2, "mul": 2, "pdiv": 2, "max": 2, "min": 2, "if_gt": 4}
TERMINALS = ("Q", "QMAX", "HW", "AW", "AP", "SG", "CG", "CUR", "QO", "PA")


def _safe(value: float) -> float:
    number = float(value)
    if math.isnan(number):
        return 0.0
    if number == math.inf:
        return 1e6
    if number == -math.inf:
        return -1e6
    return float(np.clip(number, -1e6, 1e6))


def _pdiv(a: float, b: float) -> float:
    return 1.0 if abs(b) < 1e-3 else _safe(a / b)


FUNCTIONS: dict[str, Callable[..., float]] = {
    "add": lambda a, b: _safe(a + b),
    "sub": lambda a, b: _safe(a - b),
    "mul": lambda a, b: _safe(a * b),
    "pdiv": _pdiv,
    "max": lambda a, b: _safe(max(a, b)),
    "min": lambda a, b: _safe(min(a, b)),
    "if_gt": lambda a, b, c, d: _safe(c if a > b else d),
}


def _is_terminal(tree: Tree) -> bool:
    return tree[0] in ("term", "const")


def node_count(tree: Tree) -> int:
    return 1 if _is_terminal(tree) else 1 + sum(node_count(child) for child in tree[1:])


def tree_depth(tree: Tree) -> int:
    return 1 if _is_terminal(tree) else 1 + max(tree_depth(child) for child in tree[1:])


def _random_terminal(rng: random.Random, use_pred: bool, erc_range: tuple[float, float]) -> Tree:
    choices = TERMINALS if use_pred else TERMINALS[:-1]
    if rng.random() < 0.35:
        return ("const", round(rng.uniform(*erc_range), 1))
    return ("term", rng.choice(choices))


def random_tree(
    rng: random.Random,
    max_depth: int,
    method: str = "grow",
    use_pred: bool = False,
    erc_range: tuple[float, float] = (-10.0, 10.0),
) -> Tree:
    """Create a full or grow expression tree with a root-inclusive depth limit."""
    if max_depth < 1 or method not in ("full", "grow"):
        raise ValueError("max_depth must be positive and method must be full or grow")
    if max_depth == 1 or (method == "grow" and rng.random() < 0.30):
        return _random_terminal(rng, use_pred, erc_range)
    name = rng.choice(tuple(ARITIES))
    children = tuple(random_tree(rng, max_depth - 1, method, use_pred, erc_range) for _ in range(ARITIES[name]))
    return (name, *children)


def _to_data(tree: Tree) -> Any:
    if tree[0] == "term":
        return ["term", tree[1]]
    if tree[0] == "const":
        return ["const", float(tree[1])]
    return [tree[0], *[_to_data(child) for child in tree[1:]]]


def from_data(data: Any) -> Tree:
    """Rebuild a tuple tree from JSON-compatible nested lists."""
    if not isinstance(data, list) or not data or not isinstance(data[0], str):
        raise ValueError("invalid GP tree JSON")
    kind = data[0]
    if kind == "term" and len(data) == 2 and data[1] in TERMINALS:
        return ("term", str(data[1]))
    if kind == "const" and len(data) == 2 and np.isfinite(float(data[1])):
        return ("const", float(data[1]))
    if kind not in ARITIES or len(data) != ARITIES[kind] + 1:
        raise ValueError(f"invalid GP node: {kind}")
    return (kind, *[from_data(child) for child in data[1:]])


def to_json(tree: Tree) -> str:
    return json.dumps(_to_data(tree), separators=(",", ":"), ensure_ascii=False)


def from_json(value: str) -> Tree:
    return from_data(json.loads(value))


def _expression(tree: Tree) -> str:
    kind = tree[0]
    if kind == "term":
        return f'v[{tree[1]!r}]'
    if kind == "const":
        return repr(float(tree[1]))
    return f"F[{kind!r}]({', '.join(_expression(child) for child in tree[1:])})"


def compile_tree(tree: Tree) -> Callable[[dict[str, float]], float]:
    """Compile a closed-set tree with no builtins or user-supplied source text."""
    if not isinstance(tree, tuple) or not tree:
        raise ValueError("tree must be a non-empty tuple")
    code = compile(_expression(tree), "<gp-tree>", "eval")
    safe_globals = {"__builtins__": {}, "F": FUNCTIONS}

    def program(values: dict[str, float]) -> float:
        safe_values = {key: _safe(value) for key, value in values.items()}
        return _safe(eval(code, safe_globals, {"v": safe_values}))

    return program


def interpret(tree: Tree, values: dict[str, float]) -> float:
    """Straight recursive evaluator retained as the correctness reference."""
    kind = tree[0]
    if kind == "term":
        return _safe(values.get(tree[1], 0.0))
    if kind == "const":
        return _safe(tree[1])
    children = [interpret(child, values) for child in tree[1:]]
    return _safe(FUNCTIONS[kind](*children))


def to_infix(tree: Tree) -> str:
    """Render a tree as a readable function-call expression."""
    if tree[0] == "term":
        return str(tree[1])
    if tree[0] == "const":
        return f"{float(tree[1]):.1f}"
    return f"{tree[0]}({', '.join(to_infix(child) for child in tree[1:])})"


def simplify(tree: Tree) -> Tree:
    """Apply display-only constant folding and elementary identities."""
    if _is_terminal(tree):
        return tree
    children = tuple(simplify(child) for child in tree[1:])
    candidate = (tree[0], *children)
    if all(child[0] == "const" for child in children):
        value = FUNCTIONS[tree[0]](*(float(child[1]) for child in children))
        return ("const", round(_safe(value), 1))
    name = tree[0]
    a = children[0]
    b = children[1] if len(children) > 1 else None
    if name == "add" and b and b[0] == "const" and b[1] == 0:
        return a
    if name == "add" and a[0] == "const" and a[1] == 0:
        return b
    if name == "sub" and a == b:
        return ("const", 0.0)
    if name == "sub" and b[0] == "const" and b[1] == 0:
        return a
    if name == "mul" and b and b[0] == "const" and b[1] == 1:
        return a
    if name == "mul" and a[0] == "const" and a[1] == 1:
        return b
    if name == "mul" and ((a[0] == "const" and a[1] == 0) or (b and b[0] == "const" and b[1] == 0)):
        return ("const", 0.0)
    if name == "pdiv" and b and b[0] == "const" and b[1] == 1:
        return a
    return candidate


def _paths(tree: Tree, path: tuple[int, ...] = ()) -> list[tuple[int, ...]]:
    result = [path]
    if not _is_terminal(tree):
        for ix, child in enumerate(tree[1:]):
            result.extend(_paths(child, (*path, ix)))
    return result


def _get_subtree(tree: Tree, path: tuple[int, ...]) -> Tree:
    for ix in path:
        tree = tree[ix + 1]
    return tree


def _replace_subtree(tree: Tree, path: tuple[int, ...], replacement: Tree) -> Tree:
    if not path:
        return replacement
    child_ix = path[0]
    children = list(tree[1:])
    children[child_ix] = _replace_subtree(children[child_ix], path[1:], replacement)
    return (tree[0], *children)


def _select_path(tree: Tree, rng: random.Random) -> tuple[int, ...]:
    paths = _paths(tree)
    internal = [path for path in paths if not _is_terminal(_get_subtree(tree, path))]
    leaves = [path for path in paths if _is_terminal(_get_subtree(tree, path))]
    if internal and rng.random() < 0.90:
        return rng.choice(internal)
    return rng.choice(leaves if leaves else paths)


def _valid(tree: Tree, settings: config.GPConfig) -> bool:
    return tree_depth(tree) <= settings.max_depth and node_count(tree) <= settings.max_nodes


def crossover(a: Tree, b: Tree, rng: random.Random, settings: config.GPConfig) -> tuple[Tree, Tree]:
    """Swap subtrees, retrying invalid offspring at most five times."""
    for _ in range(5):
        path_a, path_b = _select_path(a, rng), _select_path(b, rng)
        child_a = _replace_subtree(a, path_a, _get_subtree(b, path_b))
        child_b = _replace_subtree(b, path_b, _get_subtree(a, path_a))
        if _valid(child_a, settings) and _valid(child_b, settings):
            return child_a, child_b
    return a, b


def mutate(tree: Tree, rng: random.Random, settings: config.GPConfig, use_pred: bool = False) -> Tree:
    """Replace one selected subtree with a bounded grow tree."""
    for _ in range(5):
        path = _select_path(tree, rng)
        remaining = settings.max_depth - len(path)
        depth = min(rng.randint(1, 3), remaining)
        if depth < 1:
            continue
        replacement = random_tree(rng, depth, "grow", use_pred, settings.erc_range)
        child = _replace_subtree(tree, path, replacement)
        if _valid(child, settings):
            return child
    return tree


def _initial_population(rng: random.Random, settings: config.GPConfig, use_pred: bool) -> list[Tree]:
    population = []
    depths = list(range(settings.initial_depth[0], settings.initial_depth[1] + 1))
    for ix in range(settings.population):
        depth = depths[ix % len(depths)]
        method = "full" if ix % 2 == 0 else "grow"
        candidate = None
        for _ in range(50):
            candidate = random_tree(rng, depth, method, use_pred, settings.erc_range)
            if _valid(candidate, settings):
                break
        if candidate is None or not _valid(candidate, settings):
            terminal_a = _random_terminal(rng, use_pred, settings.erc_range)
            terminal_b = _random_terminal(rng, use_pred, settings.erc_range)
            candidate = ("add", terminal_a, terminal_b)
        population.append(candidate)
    return population


def _canonical(tree: Tree) -> str:
    return to_json(tree)


def fitness_value(mean_cost: float, mean_rejected_rate: float, nodes: int, settings: config.GPConfig | None = None) -> float:
    """Combine shared traffic cost, rejected-request rate, and parsimony."""
    cfg = settings or config.GPConfig()
    value = mean_cost + cfg.rejected_rate_weight * mean_rejected_rate + cfg.parsimony * nodes
    if not np.isfinite(value):
        raise ValueError("GP fitness must be finite")
    return float(value)


def _fitness_worker(payload: tuple[Tree, bool, list[TreeItem]]) -> tuple[float, float]:
    """Evaluate one tree over the supplied training scenarios in a worker."""
    tree, use_pred, items = payload
    program = compile_tree(tree)
    costs, rejected = [], []
    controller = GPController(tree, use_pred=use_pred, program=program)
    for _, arrivals, pred in items:
        metrics, _ = run_episode(controller, arrivals, prediction=pred)
        costs.append(float(metrics["cost"]))
        rejected.append(float(metrics["rejected_rate"]))
    return sum(costs) / len(costs), sum(rejected) / len(rejected)


def _validation_worker(payload: tuple[Tree, bool, list[TreeItem]]) -> tuple[float, list[dict] | None]:
    tree, use_pred, items = payload
    program = compile_tree(tree)
    controller = GPController(tree, use_pred=use_pred, program=program)
    costs = []
    first_trace = None
    for ix, (_, arrivals, pred) in enumerate(items):
        metrics, trace = run_episode(controller, arrivals, record_trace=(ix == 0), prediction=pred)
        costs.append(float(metrics["cost"]))
        if ix == 0:
            first_trace = trace
    return sum(costs) / len(costs), first_trace


@dataclass
class GPRun:
    seed: int
    tree: Tree
    train_cost: float
    validation_cost: float
    train_fitness: float
    nodes: int
    depth: int
    fitness_evaluation_calls: int
    unique_fitness_evaluations: int
    training_simulation_episodes: int
    validation_simulation_episodes: int
    runtime_s: float
    history: list[dict]
    hall_of_fame: list[Tree]
    use_pred: bool
    explanation: dict[str, Any]


def evolve_run(
    seed: int,
    train_items: list[TreeItem],
    validation_items: list[TreeItem],
    gp_config: config.GPConfig | None = None,
    workers: int = 1,
    use_pred: bool = False,
) -> GPRun:
    """Evolve one GP run using only supplied training and validation scenarios."""
    settings = gp_config or config.GPConfig()
    if workers < 1 or not train_items or not validation_items:
        raise ValueError("GP requires positive workers and non-empty train/validation sets")
    if use_pred and any(item[2] is None for item in train_items + validation_items):
        raise ValueError("GP + Ensemble requires prebuilt predictions for train and validation")
    rng = random.Random(seed)
    started = perf_counter()
    fitness_cache: dict[str, tuple[float, float, float]] = {}
    calls = unique = episode_count = 0
    hall: dict[str, tuple[float, Tree]] = {}
    population = _initial_population(rng, settings, use_pred)
    history: list[dict] = []
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None

    def evaluate_population(trees: list[Tree]) -> list[float]:
        nonlocal calls, unique, episode_count
        calls += len(trees)
        keys = [_canonical(tree) for tree in trees]
        missing: dict[str, Tree] = {}
        for key, tree in zip(keys, trees, strict=True):
            if key not in fitness_cache:
                missing.setdefault(key, tree)
        payloads = [(tree, use_pred, train_items) for tree in missing.values()]
        if payloads:
            results = map(_fitness_worker, payloads) if executor is None else executor.map(_fitness_worker, payloads)
            for (key, tree), (mean_cost, mean_rejected) in zip(missing.items(), results, strict=True):
                fitness = fitness_value(mean_cost, mean_rejected, node_count(tree), settings)
                fitness_cache[key] = (fitness, mean_cost, mean_rejected)
                hall[key] = (fitness, tree)
            unique += len(payloads)
            episode_count += len(payloads) * len(train_items)
        return [fitness_cache[key][0] for key in keys]

    try:
        fitnesses = evaluate_population(population)
        for generation in range(settings.generations + 1):
            for tree, fitness in zip(population, fitnesses, strict=True):
                hall[_canonical(tree)] = min(hall.get(_canonical(tree), (fitness, tree)), (fitness, tree), key=lambda pair: pair[0])
            ranked = sorted(range(len(population)), key=lambda i: (fitnesses[i], node_count(population[i]), _canonical(population[i])))
            best_ix = ranked[0]
            history.append({
                "generation": generation,
                "best_fitness": fitnesses[best_ix],
                "mean_fitness": sum(fitnesses) / len(fitnesses),
                "best_nodes": node_count(population[best_ix]),
                "mean_nodes": sum(node_count(tree) for tree in population) / len(population),
                "best_depth": tree_depth(population[best_ix]),
                "cumulative_fitness_evaluation_calls": calls,
                "cumulative_unique_fitness_evaluations": unique,
                "cumulative_training_episodes": episode_count,
                "elapsed_s": perf_counter() - started,
            })
            if generation == settings.generations:
                break
            next_population = [population[ix] for ix in ranked[:settings.elites]]
            while len(next_population) < settings.population:
                parent_a = population[min(rng.sample(range(len(population)), settings.tournament), key=lambda i: (fitnesses[i], i))]
                parent_b = population[min(rng.sample(range(len(population)), settings.tournament), key=lambda i: (fitnesses[i], i))]
                choice = rng.random()
                if choice < settings.crossover_probability:
                    children = crossover(parent_a, parent_b, rng, settings)
                elif choice < settings.crossover_probability + settings.mutation_probability:
                    children = (mutate(parent_a, rng, settings, use_pred),)
                else:
                    children = (parent_a,)
                for child in children:
                    if len(next_population) >= settings.population:
                        break
                    if not _valid(child, settings):
                        child = parent_a
                    next_population.append(child)
            new_trees = next_population[settings.elites:]
            new_fitnesses = evaluate_population(new_trees)
            next_fitnesses = fitnesses[:0]
            for elite in next_population[:settings.elites]:
                next_fitnesses.append(fitness_cache[_canonical(elite)][0])
            next_fitnesses.extend(new_fitnesses)
            population, fitnesses = next_population, next_fitnesses

        hof = [tree for _, tree in sorted(hall.values(), key=lambda pair: (pair[0], node_count(pair[1]), _canonical(pair[1])))[:5]]
        if not hof:
            raise RuntimeError("GP hall of fame is empty")
        validation_payloads = [(tree, use_pred, validation_items) for tree in hof]
        validation_outputs = list(map(_validation_worker, validation_payloads)) if executor is None else list(executor.map(_validation_worker, validation_payloads))
        validation_results = [output[0] for output in validation_outputs]
        validation_ix = min(range(len(hof)), key=lambda i: (validation_results[i], node_count(hof[i]), _canonical(hof[i])))
        tree = hof[validation_ix]
        key = _canonical(tree)
        train_cost = fitness_cache[key][1]
        train_fitness = fitness_cache[key][0]
        trace = validation_outputs[validation_ix][1] or []
        decision_rows = [row for row in trace if row.get("decision")]
        if decision_rows:
            sample_indices = np.linspace(0, len(decision_rows) - 1, min(5, len(decision_rows))).round().astype(int)
            sample_states = []
            for row_ix in sample_indices:
                row = decision_rows[int(row_ix)]
                sample_states.append(Observation(
                    time=int(row["t"]), phase=int(row["phase"]), time_in_phase=int(row["obs_time_in_phase"]),
                    queues=tuple(int(row[f"obs_queue_{i}"]) for i in range(8)),
                    head_wait=tuple(float(row[f"obs_head_wait_{i}"]) for i in range(8)),
                    sum_wait=tuple(float(row[f"obs_sum_wait_{i}"]) for i in range(8)),
                    approaching=tuple(int(row[f"obs_approaching_{i}"]) for i in range(8)),
                    since_green=tuple(int(row[f"obs_since_green_{i}"]) for i in range(4)),
                    pred=tuple(float(row[f"obs_pred_{i}"]) for i in range(4)) if use_pred else None,
                ))
        else:
            sample_states = []
        explanation = explain_rule(tree, sample_states, use_pred)
        return GPRun(
            seed=seed, tree=tree, train_cost=train_cost, validation_cost=validation_results[validation_ix],
            train_fitness=train_fitness, nodes=node_count(tree), depth=tree_depth(tree),
            fitness_evaluation_calls=calls, unique_fitness_evaluations=unique,
            training_simulation_episodes=episode_count,
            validation_simulation_episodes=len(hof) * len(validation_items),
            runtime_s=perf_counter() - started, history=history, hall_of_fame=hof, use_pred=use_pred,
            explanation=explanation,
        )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)


def explain_rule(tree: Tree, sample_states: Iterable[Observation], use_pred: bool = False) -> dict[str, Any]:
    """Explain the expression, terminal counts, complexity, and sample decisions."""
    from .controllers import phase_terminals

    program = compile_tree(tree)
    used: list[str] = []

    def visit(node: Tree) -> None:
        if node[0] == "term":
            used.append(node[1])
        elif node[0] != "const":
            for child in node[1:]:
                visit(child)

    visit(tree)
    counts = {name: used.count(name) for name in sorted(set(used))}
    decisions = []
    for obs in list(sample_states)[:5]:
        scores = []
        for phase in range(4):
            score = program(phase_terminals(obs, phase, use_pred))
            scores.append(float(score))
        chosen = max(range(4), key=lambda p: (scores[p], p == obs.phase, -p))
        decisions.append({"time": obs.time, "scores": scores, "chosen_phase": chosen})
    return {
        "expression": to_infix(tree), "simplified_expression": to_infix(simplify(tree)),
        "terminals": counts, "nodes": node_count(tree), "depth": tree_depth(tree),
        "decision_trace": decisions,
    }


def run_gp(
    train_items: list[TreeItem],
    validation_items: list[TreeItem],
    results_dir: Path,
    quick: bool = False,
    workers: int = 1,
    use_pred: bool = False,
) -> tuple[GPRun, list[GPRun]]:
    """Run independent GP seeds and select a run champion on validation cost."""
    settings = config.GPConfig(
        population=config.QUICK["gp_population"], generations=config.QUICK["gp_generations"]
    ) if quick else config.GPConfig()
    seeds = config.GP_RUN_SEEDS[:1] if quick else config.GP_RUN_SEEDS
    results_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    prefix = "gp_ens" if use_pred else "gp"
    for seed in seeds:
        run = evolve_run(seed, train_items, validation_items, settings, workers, use_pred)
        runs.append(run)
        pd.DataFrame(run.history).to_csv(results_dir / f"{prefix}_history_run{seed}.csv", index=False)
    champion = min(runs, key=lambda item: (item.validation_cost, item.nodes, item.seed))
    payload = {
        "champion_seed": champion.seed, "tree": _to_data(champion.tree),
        "infix": to_infix(champion.tree), "simplified": to_infix(simplify(champion.tree)),
        "nodes": champion.nodes, "depth": champion.depth,
        "terminals_used": champion.explanation["terminals"],
        "decision_trace": champion.explanation["decision_trace"],
        "train_cost": champion.train_cost, "validation_cost": champion.validation_cost,
        "train_fitness": champion.train_fitness,
        "fitness_evaluation_calls": sum(run.fitness_evaluation_calls for run in runs),
        "unique_fitness_evaluations": sum(run.unique_fitness_evaluations for run in runs),
        "training_simulation_episodes": sum(run.training_simulation_episodes for run in runs),
        "validation_simulation_episodes": sum(run.validation_simulation_episodes for run in runs),
        "runtime_s": sum(run.runtime_s for run in runs),
        "runs": [{"seed": run.seed, "tree": _to_data(run.tree), "train_cost": run.train_cost,
                  "validation_cost": run.validation_cost, "train_fitness": run.train_fitness,
                  "nodes": run.nodes, "depth": run.depth} for run in runs],
    }
    (results_dir / f"{prefix}_best.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return champion, runs
