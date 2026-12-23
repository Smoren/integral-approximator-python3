"""Эксперимент 5: ramped half-and-half инициализация + shaping fitness.

Две независимые идеи:

1. Ramped half-and-half (RHHH): классический приём инициализации популяции
   генетического программирования. Половина особей — «простые» (мало мутаций
   от затравки), половина — «сложные» (много мутаций). Это даёт и разнообразие
   размеров, и сразу часть готовых «кирпичиков».

2. Shaping fitness: если целевая функция имеет пики (эллиптический интеграл),
   MSE доминируется пиками, и градиент/отбор «не видят» остальную область.
   Логарифмическое сжатие ошибки (mse -> log1p(mse) или ранг по MSE)
   выравнивает вклад разных областей и может улучшить сходимость.

Реализация: мини-ГА из эксперимента 4 расширяется двумя флагами:
  - ramped_init: инициализация с чередованием числа мутаций;
  - shaping: fitness = -log1p(mse) вместо -mse (для отбора).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from app.fitness import FitnessConfig
from app.genetic import Individual
from app.genetic_discrete import (
    DiscreteGAConfig,
    DiscreteValues,
    discrete_mutate,
    discretize,
    tree_key,
)
from app.node import Node
from app.parser import parse
from app.tree_ops import clone, size


@dataclass
class ShapedResult:
    """Итог прогона."""

    best_mse: float
    best_size: int
    elapsed: float


def shaped_fitness(mse: float, shaping: bool) -> float:
    """Fitness для отбора: -mse или -log1p(mse) (сжатие пиков)."""
    if not np.isfinite(mse):
        return -1e12
    return -np.log1p(mse) if shaping else -mse


def run_shaped_ga(
    x_grid: np.ndarray,
    f_target: np.ndarray,
    base_tree: Node,
    config: DiscreteGAConfig,
    seed: int | None = None,
    ramped_init: bool = False,
    shaping: bool = False,
) -> ShapedResult:
    """Мини-ГА с опциональными RHHH-инициализацией и shaping fitness."""
    cfg = config
    rng = np.random.default_rng(seed)
    base_discrete = discretize(base_tree, cfg.values, rng)
    cache: dict[str, Individual] = {}

    def evaluate_individual(tree: Node) -> Individual:
        key = tree_key(tree)
        if key in cache:
            cached = cache[key]
            return Individual(clone(cached.tree), cached.fitness, {}, cached.mse)
        from app.fitness import fitness_and_mse
        _fit, mse = fitness_and_mse(tree, x_grid, f_target, cfg.fitness)
        fit = shaped_fitness(mse, shaping)
        ind = Individual(tree, fit, {}, mse)
        cache[key] = ind
        return Individual(clone(ind.tree), ind.fitness, {}, ind.mse)

    def make_initial(index: int) -> Node:
        tree = clone(base_discrete)
        if ramped_init:
            # Ramped half-and-half: половина особей простая, половина сложная.
            half = cfg.population_size // 2
            if index < half:
                mutations = int(rng.integers(0, 2))
            else:
                mutations = int(rng.integers(2, 6))
        else:
            mutations = 0 if index == 0 else int(rng.integers(0, 3))
        for _ in range(mutations):
            tree, _ = discrete_mutate(tree, rng, cfg, x_grid=x_grid)
        return tree

    def tournament(pop: list[Individual]) -> Individual:
        count = min(cfg.tournament_size, len(pop))
        idx = rng.choice(len(pop), size=count, replace=False)
        winner = pop[int(idx[0])]
        for i in idx[1:]:
            if pop[int(i)].fitness > winner.fitness:
                winner = pop[int(i)]
        return winner

    started = time.perf_counter()
    population: list[Individual] = [
        evaluate_individual(make_initial(i)) for i in range(cfg.population_size)
    ]

    for _generation in range(cfg.generations):
        population.sort(key=lambda ind: ind.fitness, reverse=True)
        next_pop: list[Individual] = [
            Individual(clone(ind.tree), ind.fitness, {}, ind.mse)
            for ind in population[: cfg.elitism]
        ]
        while len(next_pop) < cfg.population_size:
            pa = tournament(population)
            pb = tournament(population)
            from app.crossover import crossover
            if rng.random() < cfg.crossover_probability:
                (ca, _), (cb, _) = crossover(pa.tree, pb.tree, rng, rename=False)
            else:
                ca, cb = clone(pa.tree), clone(pb.tree)
            for child, parent in ((ca, pa), (cb, pb)):
                if rng.random() < cfg.mutation_probability:
                    child, _ = discrete_mutate(child, rng, cfg, x_grid=x_grid)
                if len(next_pop) < cfg.population_size:
                    next_pop.append(evaluate_individual(child))
        population = next_pop

    population.sort(key=lambda ind: ind.mse)
    best = population[0]
    return ShapedResult(best.mse, size(best.tree), time.perf_counter() - started)


def main() -> None:
    """Сравнивает базовый, RHHH и shaping варианты."""
    from experiments.harness import BENCHMARKS, make_target

    for bench_name in ('arc-sin', 'elliptic-k99', 'gauss'):
        benchmark = next(b for b in BENCHMARKS if b.name == bench_name)
        x, y = make_target(benchmark)
        base = parse('a0*x + a1*sin(b1*x + c1)')
        values = DiscreteValues(integer_range=(-5, 5))

        config = DiscreteGAConfig(
            population_size=100, generations=60, tournament_size=5, elitism=10,
            crossover_probability=0.7, mutation_probability=0.5,
            max_size=35, max_depth=9,
            fitness=FitnessConfig(size_penalty=1e-3, depth_penalty=1e-3,
                                  max_size=20, max_depth=7),
            values=values, verbose=False,
        )

        variants = {
            'base': dict(ramped_init=False, shaping=False),
            'ramped': dict(ramped_init=True, shaping=False),
            'shaping': dict(ramped_init=False, shaping=True),
            'ramped+shaping': dict(ramped_init=True, shaping=True),
        }
        line = [f'{bench_name}:']
        for name, kwargs in variants.items():
            mses: list[float] = []
            for seed in (0, 1, 2):
                r = run_shaped_ga(x, y, base, config, seed=seed, **kwargs)
                mses.append(r.best_mse)
            line.append(f'{name}={np.median(mses):.3e}')
        print('  '.join(line))


if __name__ == '__main__':
    main()