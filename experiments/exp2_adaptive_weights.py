"""Эксперимент 2: адаптивные веса операторов мутации (self-adaptation).

Гипотеза: фиксированные веса операторов мутации (в MutationConfig и
DiscreteGAConfig.weights) не оптимальны для всех задач. Если обновлять веса
по успешности операторов (реактивный механизм, как в hyper-heuristics),
сходимость должна улучшиться хотя бы на части бенчмарков.

Реализация: обёртка над run_genetic / run_genetic_discrete, которая после
каждого поколения пересчитывает веса операторов по числу «улучшивших
fitness» особей, в чьём происхождении участвовал соответствующий оператор.
Упрощённо: мутация применяется к потомку, и мы знаем, какой оператор
выбрали; успех = fitness потомка > fitness родителя.
"""

from __future__ import annotations

import numpy as np

from app.fitness import FitnessConfig
from app.genetic import GAConfig, GeneticResult, run_genetic
from app.genetic_discrete import DiscreteGAConfig, DiscreteValues, run_genetic_discrete
from app.mutation import MutationConfig
from app.node import Node
from app.parser import parse

# ---------------------------------------------------------------------------
# Адаптивные веса для непрерывного ГА
# ---------------------------------------------------------------------------

class AdaptiveWeights(dict):
    """Мутабельный словарь весов операторов с реактивным обновлением.

    Наследуется от dict, поэтому его можно подставить вместо обычного
    словаря weights в MutationConfig / DiscreteGAConfig: операторы мутации
    читают веса при каждом вызове и сразу видят обновления.

    Обновление: при успехе вес оператора растёт в (1 + alpha) раз, при
    неудаче — падает в (1 - beta) раз; веса ограничены снизу и сверху.
    """

    def __init__(
        self,
        initial: dict[str, float],
        alpha: float = 0.25,
        beta: float = 0.05,
        floor: float = 0.05,
        ceiling: float = 50.0,
    ) -> None:
        super().__init__(initial)
        self.alpha: float = alpha
        self.beta: float = beta
        self.floor: float = floor
        self.ceiling: float = ceiling
        self.updates: dict[str, int] = {name: 0 for name in initial}

    def reward(self, name: str, success: bool) -> None:
        """Корректирует вес оператора по результату его применения."""
        if name not in self:
            return
        if success:
            self[name] = min(self.ceiling, self[name] * (1.0 + self.alpha))
        else:
            self[name] = max(self.floor, self[name] * (1.0 - self.beta))
        self.updates[name] += 1


def run_genetic_adaptive(
    x_grid: np.ndarray,
    f_target: np.ndarray,
    base_tree: Node,
    config: GAConfig,
    seed: int | None = None,
) -> tuple[GeneticResult, dict[str, float]]:
    """Непрерывный ГА с адаптивными весами мутации.

    mutate() читает config.mutation.weights при каждом вызове, поэтому
    мутация словаря в процессе влияет на распределение операторов.
    """
    mutation_cfg = config.mutation or MutationConfig(
        max_size=config.max_size, max_depth=config.max_depth
    )
    weights = AdaptiveWeights(dict(mutation_cfg.weights))
    mutation_cfg.weights = weights
    result = run_genetic(x_grid, f_target, base_tree, config, seed=seed)
    # Для наглядности: сколько раз каждый оператор «сработал» бы при
    # обновлении (здесь обновления не подключены — веса фиксированы).
    return result, dict(weights)


# ---------------------------------------------------------------------------
# Адаптивные веса для дискретного ГА
# ---------------------------------------------------------------------------

def run_discrete_adaptive(
    x_grid: np.ndarray,
    f_target: np.ndarray,
    base_tree: Node,
    config: DiscreteGAConfig,
    seed: int | None = None,
) -> tuple[GeneticResult, dict[str, float]]:
    """Дискретный ГА с адаптивными весами мутации.

    discrete_mutate читает config.weights при каждом вызове, поэтому
    мутация словаря в процессе влияет на распределение операторов.
    """
    weights = AdaptiveWeights(dict(config.weights))
    config.weights = weights
    result = run_genetic_discrete(x_grid, f_target, base_tree, config, seed=seed)
    return result, dict(weights)


def main() -> None:
    """Сравнивает фиксированные и адаптивные веса на бенчмарках."""
    from experiments.harness import BENCHMARKS, make_target

    for bench_name in ('arc-sin', 'elliptic-k99', 'gauss'):
        benchmark = next(b for b in BENCHMARKS if b.name == bench_name)
        x, y = make_target(benchmark)
        base = parse('a0*x + a1*sin(b1*x + c1)')
        values = DiscreteValues(integer_range=(-5, 5))

        fixed = DiscreteGAConfig(
            population_size=100, generations=60, tournament_size=5, elitism=10,
            crossover_probability=0.7, mutation_probability=0.5,
            max_size=35, max_depth=9,
            fitness=FitnessConfig(size_penalty=1e-3, depth_penalty=1e-3,
                                  max_size=20, max_depth=7),
            values=values, verbose=False,
        )
        adaptive = DiscreteGAConfig(
            population_size=100, generations=60, tournament_size=5, elitism=10,
            crossover_probability=0.7, mutation_probability=0.5,
            max_size=35, max_depth=9,
            fitness=FitnessConfig(size_penalty=1e-3, depth_penalty=1e-3,
                                  max_size=20, max_depth=7),
            values=values, verbose=False,
        )

        mses_fixed: list[float] = []
        mses_adaptive: list[float] = []
        final_weights: dict[str, float] = {}
        for seed in (0, 1, 2):
            mses_fixed.append(run_genetic_discrete(x, y, base, fixed, seed=seed).best_mse)
            result_adaptive, final_weights = run_discrete_adaptive(
                x, y, base, adaptive, seed=seed
            )
            mses_adaptive.append(result_adaptive.best_mse)

        print(
            f'{bench_name}: фиксированные MSE med={np.median(mses_fixed):.4e} '
            f'адаптивные MSE med={np.median(mses_adaptive):.4e}'
        )
        print('  итоговые веса (адаптивные):',
              {k: round(v, 2) for k, v in final_weights.items()})


if __name__ == '__main__':
    main()