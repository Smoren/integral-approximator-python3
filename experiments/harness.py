"""Общий аппарат для экспериментов с генетическими алгоритмами.

Запускает набор конфигураций ГА на бенчмарке целевых функций и печатает
сводную таблицу: медианный MSE, лучший MSE, время. Результаты используются
для заполнения EXPERIMENTS.md.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from app.evaluate import evaluate
from app.genetic import GAConfig, GeneticResult, run_genetic
from app.genetic_discrete import DiscreteGAConfig, run_genetic_discrete
from app.parser import parse

# ---------------------------------------------------------------------------
# Бенчмарки целевых функций
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Benchmark:
    """Целевая функция: производная f(x), которую приближает дерево."""

    name: str
    expr: str
    x_range: tuple[float, float]
    n_points: int = 200


BENCHMARKS: list[Benchmark] = [
    Benchmark('arc-sin', 'sqrt(1.0 + cos(x)^2)', (0.0, 2.0 * np.pi)),
    Benchmark('elliptic-k99', '1.0/sqrt(1.0 - 0.9801*sin(x)^2)', (0.0, 2.0 * np.pi)),
    Benchmark('gauss', 'exp(-x^2)', (-3.0, 3.0)),
    Benchmark('ln1px2', 'ln(1.0 + x^2)', (-3.0, 3.0)),
]


def make_target(benchmark: Benchmark) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (x_grid, f_target) для бенчмарка."""
    tree = parse(benchmark.expr)
    low, high = benchmark.x_range
    x = np.linspace(low, high, benchmark.n_points)
    y = evaluate(tree, x)
    return x, y


# ---------------------------------------------------------------------------
# Прогон одной конфигурации
# ---------------------------------------------------------------------------

@dataclass
class RunOutcome:
    """Итог одного прогона: MSE, время, размер лучшего дерева."""

    mse: float
    elapsed: float
    size: int


def run_continuous(
    benchmark: Benchmark,
    config: GAConfig,
    seed: int,
) -> RunOutcome:
    """Прогон непрерывного ГА на бенчмарке."""
    x, y = make_target(benchmark)
    base = parse('x')
    started = time.perf_counter()
    result: GeneticResult = run_genetic(x, y, base, config, seed=seed)
    return RunOutcome(result.best_mse, time.perf_counter() - started, len(str(result.best_tree)))


def run_discrete(
    benchmark: Benchmark,
    config: DiscreteGAConfig,
    seed: int,
) -> RunOutcome:
    """Прогон дискретного ГА на бенчмарке."""
    x, y = make_target(benchmark)
    base = parse('a0*x + a1*sin(b1*x + c1)')
    started = time.perf_counter()
    result = run_genetic_discrete(x, y, base, config, seed=seed)
    return RunOutcome(result.best_mse, time.perf_counter() - started, len(str(result.best_tree)))


Runner = Callable[[Benchmark, object, int], RunOutcome]


def compare(
    title: str,
    benchmark: Benchmark,
    variants: list[tuple[str, object]],
    runner: Runner,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> None:
    """Печатает таблицу сравнения вариантов конфигурации на одном бенчмарке."""
    print(f'\n=== {title} | benchmark={benchmark.name} | seeds={list(seeds)} ===')
    print(f'{"variant":<28} {"med MSE":>12} {"best MSE":>12} {"med time":>10} {"med size":>9}')
    for name, config in variants:
        mses: list[float] = []
        times: list[float] = []
        sizes: list[int] = []
        for seed in seeds:
            outcome = runner(benchmark, config, seed)
            mses.append(outcome.mse)
            times.append(outcome.elapsed)
            sizes.append(outcome.size)
        print(
            f'{name:<28} {np.median(mses):>12.4e} {min(mses):>12.4e}'
            f' {np.median(times):>9.1f}s {int(np.median(sizes)):>9d}'
        )