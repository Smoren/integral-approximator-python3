"""Эксперимент 1: меметическое непрерывное уточнение констант.

Гипотеза: дискретный набор значений (целые + константы) слишком беден для
сложных целей (эллиптический интеграл). Если после дискретного ГА прогнать
лучшее дерево через непрерывную оптимизацию констант (L-BFGS-B), MSE должен
упасть на порядки — структура остаётся «красивой» (дискретной по форме),
а числа уточняются непрерывно.

Реализация: best_tree дискретного ГА преобразуем в дерево с параметрами
(каждая константа -> именованный param) и вызываем fit_constants.
"""

from __future__ import annotations

import numpy as np

from app.genetic_discrete import (
    DiscreteGAConfig,
    DiscreteValues,
    run_genetic_discrete,
)
from app.fitness import FitnessConfig
from app.node import Node
from app.optimize import fit_constants
from app.parser import parse
from app.printer import format_with_values
from app.tree_ops import size


def constants_to_params(tree: Node) -> Node:
    """Заменяет каждую константу на именованный параметр c{i}.

    Одинаковые значения получают один параметр, чтобы оптимизатор не
    тратил измерения на дубли.
    """
    value_to_name: dict[float, str] = {}
    counter: list[int] = [0]

    def rec(node: Node) -> Node:
        if node.op == 'const':
            assert node.value is not None
            key: float = round(node.value, 9)
            if key not in value_to_name:
                value_to_name[key] = f'c{counter[0]}'
                counter[0] += 1
            return Node('param', name=value_to_name[key], value=node.value)
        left = rec(node.left) if node.left is not None else None
        right = rec(node.right) if node.right is not None else None
        return Node(node.op, left=left, right=right)

    return rec(tree)


def memetic_refine(
    tree: Node,
    x: np.ndarray,
    y: np.ndarray,
    maxiter: int = 200,
    n_random_starts: int = 4,
    bounds: tuple[float, float] = (-100.0, 100.0),
    random_range: tuple[float, float] = (-10.0, 10.0),
) -> tuple[Node, float]:
    """Непрерывно уточняет константы дерева; возвращает (дерево, MSE)."""
    param_tree = constants_to_params(tree)
    fit_constants(
        param_tree,
        x,
        y,
        maxiter=maxiter,
        n_random_starts=n_random_starts,
        bounds=bounds,
        random_range=random_range,
    )
    from app.differentiate import derivative_raw
    from app.evaluate import evaluate

    pred = evaluate(derivative_raw(param_tree), x)
    mse = float(np.mean((pred - y) ** 2))
    return param_tree, mse


def main() -> None:
    """Сравнивает дискретный ГА и меметическую доводку на эллиптической цели."""
    from experiments.harness import BENCHMARKS, make_target

    benchmark = next(b for b in BENCHMARKS if b.name == 'elliptic-k99')
    x, y = make_target(benchmark)
    values = DiscreteValues(integer_range=(-5, 5))
    base = parse('a0*x + a1*sin(b1*x + c1)')

    config = DiscreteGAConfig(
        population_size=200,
        generations=100,
        tournament_size=5,
        elitism=20,
        crossover_probability=0.7,
        mutation_probability=0.5,
        max_size=35,
        max_depth=9,
        fitness=FitnessConfig(size_penalty=1e-3, depth_penalty=1e-3, max_size=20, max_depth=7),
        values=values,
        verbose=False,
    )

    for seed in (0, 1, 2):
        result = run_genetic_discrete(x, y, base, config, seed=seed)
        # Вариант A: уточнение в исходных границах (-100, 100).
        refined_a, mse_a = memetic_refine(result.best_tree, x, y)
        # Вариант B: мягкие границы (-10, 10) и случайные старты в (-3, 3).
        refined_b, mse_b = memetic_refine(
            result.best_tree, x, y,
            bounds=(-10.0, 10.0), random_range=(-3.0, 3.0),
        )
        print(
            f'seed={seed}: дискретный MSE={result.best_mse:.4e} '
            f'-> меметика(±100)={mse_a:.4e} меметика(±10)={mse_b:.4e} '
            f'(узлов={size(refined_b)})'
        )
        print('  структура:', format_with_values(refined_b)[:120])


if __name__ == '__main__':
    main()