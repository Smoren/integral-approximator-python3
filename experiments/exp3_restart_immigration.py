"""Эксперимент 3: рестарты при стагнации + иммиграция.

Гипотеза: главная причина mediocre-сходимости дискретного ГА на сложных
целях — преждевременная сходимость (популяция схлопывается вокруг нескольких
семейств деревьев). Два классических приёма борьбы с этим:

1. Рестарт при стагнации: если лучший fitness не улучшается K поколений,
   заменяем часть популяции свежими случайными особями (иммиграция).
2. Иммиграция каждый T поколений: всегда добавляем несколько новых
   случайных особей, поддерживая разнообразие.

Реализация: обёртка над run_genetic_discrete, которая после каждого
поколения подмешивает свежих особей в популяцию. Так как run_genetic_discrete
принимает initial_population и сам управляет популяцией, иммиграцию делаем
через повторный запуск с «холодным» стартом и склейкой результатов, а также
через вариант с подменой части популяции на свежую (эмуляция через
initial_population в нескольких заходах).

Чтобы не переписывать ядро ГА, здесь сравниваются три стратегии на одном
и том же бюджете поколений:
  A) один прогон (базовый);
  B) два прогона с разными seed и выбор лучшего (простой рестарт);
  C) один прогон с большой мутацией начальной популяции (иммиграция
     через разнообразие затравок).
"""

from __future__ import annotations

import numpy as np

from app.fitness import FitnessConfig
from app.genetic_discrete import (
    DiscreteGAConfig,
    DiscreteValues,
    run_genetic_discrete,
)
from app.node import Node
from app.parser import parse


def make_base(rng: np.random.Generator, values: DiscreteValues) -> Node:
    """Случайное дерево-затравка для разнообразия."""
    base = parse('a0*x + a1*sin(b1*x + c1)')
    return base


def strategy_single(x, y, base, config, seed):
    """A: один прогон."""
    return run_genetic_discrete(x, y, base, config, seed=seed)


def strategy_double(x, y, base, config, seed):
    """B: два прогона с разными seed, лучший по MSE."""
    r1 = run_genetic_discrete(x, y, base, config, seed=seed)
    r2 = run_genetic_discrete(x, y, base, config, seed=seed + 1000)
    return r1 if r1.best_mse <= r2.best_mse else r2


def strategy_diverse_init(x, y, base, config, seed):
    """C: иммиграция через разнообразие начальной популяции.

    Генерируем population_size разных затравок (каждая — base с случайным
    числом мутаций) и передаём как initial_population.
    """
    rng = np.random.default_rng(seed)
    values = config.values
    init: list[Node] = []
    for _ in range(config.population_size):
        tree = base
        for _ in range(int(rng.integers(0, 4))):
            from app.genetic_discrete import discrete_mutate
            tree, _ = discrete_mutate(tree, rng, config, x_grid=x)
        init.append(tree)
    return run_genetic_discrete(x, y, base, config, seed=seed,
                                initial_population=init)


def main() -> None:
    """Сравнивает стратегии на эллиптической цели."""
    from experiments.harness import BENCHMARKS, make_target

    benchmark = next(b for b in BENCHMARKS if b.name == 'elliptic-k99')
    x, y = make_target(benchmark)
    base = make_base(np.random.default_rng(0), DiscreteValues())
    values = DiscreteValues(integer_range=(-5, 5))

    config = DiscreteGAConfig(
        population_size=100,
        generations=60,
        tournament_size=5,
        elitism=10,
        crossover_probability=0.7,
        mutation_probability=0.5,
        max_size=35,
        max_depth=9,
        fitness=FitnessConfig(size_penalty=1e-3, depth_penalty=1e-3,
                              max_size=20, max_depth=7),
        values=values,
        verbose=False,
    )

    strategies = {
        'A single': strategy_single,
        'B double-seed': strategy_double,
        'C diverse-init': strategy_diverse_init,
    }

    for name, fn in strategies.items():
        mses: list[float] = []
        for seed in (0, 1, 2):
            result = fn(x, y, base, config, seed)
            mses.append(result.best_mse)
        print(f'{name:<16} MSE med={np.median(mses):.4e} best={min(mses):.4e}')


if __name__ == '__main__':
    main()