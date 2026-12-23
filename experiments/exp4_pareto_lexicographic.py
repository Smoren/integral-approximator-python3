"""Эксперимент 4: лексикографический отбор по Парето (MSE vs размер).

Гипотеза: линейные штрафы за размер/глубину (FitnessConfig.size_penalty)
— грубый инструмент: один вес на все деревья, и он либо душит сложность,
либо её не замечает. Лексикографический отбор (сначала минимизируем MSE,
при равенстве/близости MSE — минимизируем размер) даёт фронт Парето без
ручного подбора весов.

Реализация: кастомная функция сравнения особей для tournament и элитизма.
Поскольку run_genetic_discrete использует внутренний tournament по ind.fitness,
здесь мы эмулируем лексикографический отбор, подменяя fitness на
«mse-ранг + штраф за размер» или вводя обёртку. Самый честный способ —
написать собственный мини-ГА в этом файле, использующий те же операторы
мутации, но с лексикографическим сравнением. Это заодно проверяет, что
операторы переиспользуемы.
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
class ParetoResult:
    """Итог прогона: фронт Парето (mse, size) и лучшее по MSE дерево."""

    best_mse: float
    best_size: int
    front: list[tuple[float, int]]
    elapsed: float


def lex_better(a: Individual, b: Individual, mse_tol: float) -> bool:
    """True, если особь a лексикографически лучше b.

    Сначала сравниваем MSE с допуском mse_tol (относительным): если MSE
    различается меньше, чем на tol, выигрывает меньшее дерево.
    """
    if a.mse < b.mse * (1.0 - mse_tol):
        return True
    if b.mse < a.mse * (1.0 - mse_tol):
        return False
    # MSE «считаются равными» — сравниваем размер.
    return size(a.tree) < size(b.tree)


def run_lexicographic_ga(
    x_grid: np.ndarray,
    f_target: np.ndarray,
    base_tree: Node,
    config: DiscreteGAConfig,
    seed: int | None = None,
    mse_tol: float = 0.05,
) -> ParetoResult:
    """Мини-ГА с лексикографическим отбором (MSE, затем размер).

    Использует те же операторы мутации (discrete_mutate) и кроссовер,
    что и основной дискретный ГА, но отбор — лексикографический.
    """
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
        fit, mse = fitness_and_mse(tree, x_grid, f_target, cfg.fitness)
        ind = Individual(tree, fit, {}, mse)
        cache[key] = ind
        return Individual(clone(ind.tree), ind.fitness, {}, ind.mse)

    def make_initial(index: int) -> Node:
        tree = clone(base_discrete)
        mutations = 0 if index == 0 else int(rng.integers(0, 3))
        for _ in range(mutations):
            tree, _ = discrete_mutate(tree, rng, cfg, x_grid=x_grid)
        return tree

    def tournament(pop: list[Individual]) -> Individual:
        count = min(cfg.tournament_size, len(pop))
        idx = rng.choice(len(pop), size=count, replace=False)
        winner = pop[int(idx[0])]
        for i in idx[1:]:
            if lex_better(pop[int(i)], winner, mse_tol):
                winner = pop[int(i)]
        return winner

    started = time.perf_counter()
    population: list[Individual] = [
        evaluate_individual(make_initial(i)) for i in range(cfg.population_size)
    ]

    for _generation in range(cfg.generations):
        population.sort(key=lambda ind: (ind.mse, size(ind.tree)))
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

    population.sort(key=lambda ind: (ind.mse, size(ind.tree)))
    best = population[0]
    # Фронт Парето: уникальные пары (mse, size), отсортированные по mse.
    front = sorted({(round(ind.mse, 12), size(ind.tree)) for ind in population})
    return ParetoResult(best.mse, size(best.tree), front, time.perf_counter() - started)


def main() -> None:
    """Сравнивает линейный штраф и лексикографический отбор."""
    from experiments.harness import BENCHMARKS, make_target
    from app.genetic_discrete import run_genetic_discrete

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

        mses_linear: list[float] = []
        sizes_linear: list[int] = []
        mses_lex: list[float] = []
        sizes_lex: list[int] = []
        for seed in (0, 1, 2):
            r_lin = run_genetic_discrete(x, y, base, config, seed=seed)
            mses_linear.append(r_lin.best_mse)
            sizes_linear.append(size(r_lin.best_tree))
            r_lex = run_lexicographic_ga(x, y, base, config, seed=seed)
            mses_lex.append(r_lex.best_mse)
            sizes_lex.append(r_lex.best_size)

        print(
            f'{bench_name}: линейный штраф MSE med={np.median(mses_linear):.4e} '
            f'size med={int(np.median(sizes_linear))} | '
            f'лексикограф MSE med={np.median(mses_lex):.4e} '
            f'size med={int(np.median(sizes_lex))}'
        )


if __name__ == '__main__':
    main()