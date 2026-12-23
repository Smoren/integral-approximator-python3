"""Генетический алгоритм поиска структуры дерева-кандидата.

Особь — символьное дерево. Перед вычислением fitness параметры особи
настраиваются оптимизатором (fit_constants), то есть генетический алгоритм
подбирает только структуру, а численные значения параметров — L-BFGS-B.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np

from app.crossover import crossover
from app.differentiate import derivative_raw
from app.evaluate import evaluate
from app.fitness import FitnessConfig, fitness
from app.mutation import MutationConfig, mutate
from app.node import Node
from app.optimize import fit_constants
from app.printer import format_with_names
from app.tree_ops import (
    apply_neutral_reductions,
    clone,
    collapse_constant_branches,
    depth,
    param_values,
    size,
)


@dataclass
class GAConfig:
    """Настройки генетического алгоритма."""

    population_size: int = 30
    generations: int = 20
    tournament_size: int = 3
    elitism: int = 2
    crossover_probability: float = 0.7
    mutation_probability: float = 0.5
    max_size: int | None = 50
    max_depth: int | None = 10
    maxiter: int = 100
    n_random_starts: int = 2
    fitness: FitnessConfig = field(default_factory=FitnessConfig)
    mutation: MutationConfig | None = None
    neutral_tolerance: float = 1e-3
    constant_tolerance: float = 1e-3
    collapse_constants: bool = True
    # Ramped half-and-half инициализация: половина начальной популяции
    # «простая» (0-1 мутаций от затравки), половина «сложная» (2-5 мутаций).
    # Увеличивает разнообразие и борется с преждевременной сходимостью.
    ramped_init: bool = False
    verbose: bool = True


@dataclass
class Individual:
    """Особь популяции: дерево, его fitness и найденные параметры."""

    tree: Node
    fitness: float
    params: dict[str, float]
    mse: float


@dataclass
class GeneticResult:
    """Результат работы генетического алгоритма."""

    best_tree: Node
    best_fitness: float
    best_params: dict[str, float]
    best_mse: float
    history: list[float]


def run_genetic(
    x_grid: np.ndarray,
    f_target: np.ndarray,
    base_tree: Node,
    config: GAConfig | None = None,
    seed: int | None = None,
    initial_population: list[Node] | None = None,
) -> GeneticResult:
    """Запускает генетический алгоритм и возвращает лучшую особь.

    Параметры:
      - x_grid, f_target — сетка и целевые значения производной;
      - base_tree — дерево-затравка для начальной популяции;
      - config — настройки ГА;
      - seed — зерно генератора для воспроизводимости;
      - initial_population — готовые деревья для начальной популяции
        (если заданы, используются вместо мутаций base_tree).

    Перед оценкой каждой особи вызывается fit_constants; fitness считается
    как -MSE производной минус штрафы из config.fitness.
    """
    cfg: GAConfig = config or GAConfig()
    rng: np.random.Generator = np.random.default_rng(seed)

    mutation_cfg: MutationConfig = cfg.mutation or MutationConfig(
        max_size=cfg.max_size,
        max_depth=cfg.max_depth,
    )
    mutation_cfg = replace(
        mutation_cfg,
        max_size=mutation_cfg.max_size if mutation_cfg.max_size is not None else cfg.max_size,
        max_depth=mutation_cfg.max_depth if mutation_cfg.max_depth is not None else cfg.max_depth,
        neutral_tolerance=cfg.neutral_tolerance,
        constant_tolerance=cfg.constant_tolerance,
        x_grid=x_grid,
    )

    cache: dict[str, Individual] = {}

    def evaluate_individual(tree: Node) -> Individual:
        """Оптимизирует параметры клона дерева и считает fitness."""
        key: str = format_with_names(tree)
        if key in cache:
            cached: Individual = cache[key]
            return Individual(
                tree=clone(cached.tree),
                fitness=cached.fitness,
                params=dict(cached.params),
                mse=cached.mse,
            )

        candidate: Node = clone(tree)
        params: dict[str, float] = fit_constants(
            candidate,
            x_grid,
            f_target,
            maxiter=cfg.maxiter,
            n_random_starts=cfg.n_random_starts,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        if cfg.collapse_constants:
            candidate = apply_neutral_reductions(
                candidate, cfg.neutral_tolerance, x_grid=x_grid
            )
            candidate = collapse_constant_branches(
                candidate, x_grid, cfg.constant_tolerance
            )
            params = param_values(candidate)
        fit_value: float = fitness(candidate, x_grid, f_target, cfg.fitness)

        d_tree: Node = derivative_raw(candidate)
        pred: np.ndarray = evaluate(d_tree, x_grid)
        if np.any(np.isnan(pred)) or np.any(np.isinf(pred)):
            mse: float = float('inf')
        else:
            mse = float(np.mean((pred - f_target) ** 2))

        individual: Individual = Individual(
            tree=candidate, fitness=fit_value, params=params, mse=mse
        )
        cache[key] = individual
        return Individual(
            tree=clone(individual.tree),
            fitness=individual.fitness,
            params=dict(individual.params),
            mse=individual.mse,
        )

    def within_limits(tree: Node) -> bool:
        """Проверяет лимиты размера и глубины."""
        if cfg.max_size is not None and size(tree) > cfg.max_size:
            return False
        if cfg.max_depth is not None and depth(tree) > cfg.max_depth:
            return False
        return True

    def make_initial_tree(index: int) -> Node:
        """Создаёт особь начальной популяции."""
        if initial_population is not None and index < len(initial_population):
            return clone(initial_population[index])
        tree: Node = clone(base_tree)
        if cfg.ramped_init:
            # Ramped half-and-half: первая половина особей простая,
            # вторая — сложная (больше мутаций от затравки).
            half: int = cfg.population_size // 2
            mutations = int(rng.integers(0, 2)) if index < half else int(rng.integers(2, 6))
        else:
            mutations = 0 if index == 0 else int(rng.integers(0, 3))
        for _ in range(mutations):
            tree, _ = mutate(tree, rng, mutation_cfg)
        return tree

    def tournament(population: list[Individual]) -> Individual:
        """Турнирный отбор: лучший из случайной выборки."""
        count: int = min(cfg.tournament_size, len(population))
        indices: np.ndarray = rng.choice(len(population), size=count, replace=False)
        winner: Individual = population[int(indices[0])]
        for idx in indices[1:]:
            candidate: Individual = population[int(idx)]
            if candidate.fitness > winner.fitness:
                winner = candidate
        return winner

    started_at: float = time.perf_counter()

    def report(step: str, individual: Individual) -> None:
        """Печатает строку прогресса, если включён verbose."""
        if not cfg.verbose:
            return
        elapsed: float = time.perf_counter() - started_at
        print(
            f'{step} | популяция={cfg.population_size}'
            f' | лучший fitness={individual.fitness:.4e}'
            f' | MSE={individual.mse:.4e}'
            f' | узлов={size(individual.tree)}'
            f' | глубина={depth(individual.tree)}'
            f' | кэш={len(cache)}'
            f' | {elapsed:.1f}s',
            flush=True,
        )

    # Начальная популяция. Оцениваем по одной особи, чтобы при прерывании
    # (Ctrl+C или кнопка Stop в Jupyter) сохранить уже найденных кандидатов.
    population: list[Individual] = []
    interrupted: bool = False
    try:
        for index in range(cfg.population_size):
            population.append(evaluate_individual(make_initial_tree(index)))
    except KeyboardInterrupt:
        interrupted = True
        if cfg.verbose:
            print(
                '\nВыполнение прервано: возвращаю лучший найденный результат.',
                flush=True,
            )

    if not population:
        # Прервали на самой первой особи — возвращаем базовое дерево без
        # оптимизации, чтобы result всё равно был заполнен.
        fallback: Node = clone(base_tree)
        fallback_fitness: float = fitness(fallback, x_grid, f_target, cfg.fitness)
        fallback_pred: np.ndarray = evaluate(derivative_raw(fallback), x_grid)
        fallback_mse: float = (
            float('inf')
            if np.any(np.isnan(fallback_pred)) or np.any(np.isinf(fallback_pred))
            else float(np.mean((fallback_pred - f_target) ** 2))
        )
        population = [
            Individual(
                tree=fallback,
                fitness=fallback_fitness,
                params=param_values(fallback),
                mse=fallback_mse,
            )
        ]

    best: Individual = max(population, key=lambda ind: ind.fitness)
    history: list[float] = [best.fitness]
    report(f'Поколение 0/{cfg.generations}', best)

    for generation in range(1, cfg.generations + 1):
        if interrupted:
            break

        population.sort(key=lambda ind: ind.fitness, reverse=True)

        next_population: list[Individual] = []
        try:
            next_population.extend(
                Individual(
                    tree=clone(ind.tree),
                    fitness=ind.fitness,
                    params=dict(ind.params),
                    mse=ind.mse,
                )
                for ind in population[: cfg.elitism]
            )

            while len(next_population) < cfg.population_size:
                parent_a: Individual = tournament(population)
                parent_b: Individual = tournament(population)

                if rng.random() < cfg.crossover_probability:
                    (child_a, _), (child_b, _) = crossover(
                        parent_a.tree, parent_b.tree, rng, rename=True
                    )
                else:
                    child_a = clone(parent_a.tree)
                    child_b = clone(parent_b.tree)

                for child_tree, fallback_parent in (
                    (child_a, parent_a),
                    (child_b, parent_b),
                ):
                    if rng.random() < cfg.mutation_probability:
                        child_tree, _ = mutate(child_tree, rng, mutation_cfg)
                    if not within_limits(child_tree):
                        child_tree = clone(fallback_parent.tree)
                    if len(next_population) < cfg.population_size:
                        next_population.append(evaluate_individual(child_tree))
        except KeyboardInterrupt:
            interrupted = True
            # Учитываем и прошлое поколение, и уже оценённую часть нового.
            population = population + next_population
            best = max(population, key=lambda ind: ind.fitness)
            history.append(best.fitness)
            report(f'Поколение {generation}/{cfg.generations} (прервано)', best)
            if cfg.verbose:
                print(
                    '\nВыполнение прервано: возвращаю лучший найденный результат.',
                    flush=True,
                )
            break

        population = next_population
        best = max(population, key=lambda ind: ind.fitness)
        history.append(best.fitness)
        report(f'Поколение {generation}/{cfg.generations}', best)

    population.sort(key=lambda ind: ind.fitness, reverse=True)
    best = population[0]
    return GeneticResult(
        best_tree=best.tree,
        best_fitness=best.fitness,
        best_params=dict(best.params),
        best_mse=best.mse,
        history=history,
    )
