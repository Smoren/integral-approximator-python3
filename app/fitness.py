"""Fitness-функция особи для генетического алгоритма."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.differentiate import derivative_raw
from app.evaluate import evaluate
from app.node import Node
from app.tree_ops import depth, size


@dataclass
class FitnessConfig:
    """Настройки fitness-функции.

    Штрафы линейны по превышению лимита: если max_size (max_depth) задан,
    штрафуется только превышение; если не задан — штрафуется само значение
    (size или depth) целиком.
    """

    size_penalty: float = 0.0
    depth_penalty: float = 0.0
    max_size: int | None = None
    max_depth: int | None = None


def fitness_and_mse(
    tree: Node,
    x_grid: np.ndarray,
    f_target: np.ndarray,
    config: FitnessConfig | None = None,
) -> tuple[float, float]:
    """Fitness особи и MSE производной за один расчёт.

    Возвращает (fitness, mse). Если производная даёт NaN/Inf, fitness равен
    -1e12, а mse — inf.
    """
    cfg: FitnessConfig = config or FitnessConfig()

    d_tree: Node = derivative_raw(tree)
    pred: np.ndarray = evaluate(d_tree, x_grid)
    if np.any(np.isnan(pred)) or np.any(np.isinf(pred)):
        return -1e12, float('inf')

    mse: float = float(np.mean((pred - f_target) ** 2))
    node_count: int = size(tree)
    tree_depth: int = depth(tree)

    size_metric: int = (
        max(0, node_count - cfg.max_size) if cfg.max_size is not None else node_count
    )
    depth_metric: int = (
        max(0, tree_depth - cfg.max_depth) if cfg.max_depth is not None else tree_depth
    )
    penalty: float = cfg.size_penalty * size_metric + cfg.depth_penalty * depth_metric
    return -mse - penalty, mse


def fitness(
    tree: Node,
    x_grid: np.ndarray,
    f_target: np.ndarray,
    config: FitnessConfig | None = None,
) -> float:
    """Fitness особи: -MSE производной минус штрафы за размер и глубину.

    Значения параметров берутся из узлов дерева (поле value). Если производная
    даёт NaN/Inf, возвращается большое отрицательное значение.
    """
    return fitness_and_mse(tree, x_grid, f_target, config)[0]
