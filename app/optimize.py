from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from scipy.optimize import minimize

from app.analysis import collect_param_nodes, get_params
from app.autodiff import evaluate_mse_and_grad
from app.differentiate import derivative_raw

if TYPE_CHECKING:
    from app.node import Node

Bounds = tuple[float, float]
LossAndGradFn = Callable[[np.ndarray], tuple[float, np.ndarray]]


def optimize_constants(
    node: Node,
    x_grid: np.ndarray,
    f_target: np.ndarray,
    maxiter: int = 50,
    bounds: Bounds = (-100.0, 100.0),
) -> dict[str, float]:
    """Подгоняет параметры дерева так, чтобы его производная совпадала с f_target.

    Оптимизируются только параметры, реально входящие в производную
    (уникальные имена узлов 'param' в сыром дереве производной).
    Возвращает словарь name -> оптимальное значение. Найденные значения
    также записываются в поле value соответствующих узлов дерева.
    """
    # Сырая производная строится один раз до minimize; simplify() не
    # применяем, чтобы не потерять зависимость от параметров. Значения
    # параметров передаются явно в evaluate, поэтому мутации узлов нет.
    d_tree: Node = derivative_raw(node)
    param_nodes: list[Node] = get_params(d_tree)
    if not param_nodes:
        return {}

    keys: list[str]
    initial_params: np.ndarray
    keys, initial_params = _prepare_start(param_nodes)
    loss_and_grad: LossAndGradFn = _make_loss_and_grad_fn(
        d_tree, keys, x_grid, f_target
    )

    result, _ = _run_minimize(loss_and_grad, keys, initial_params, maxiter, bounds)
    _write_params(node, result)
    return result


def fit_constants(
    node: Node,
    x_grid: np.ndarray,
    f_target: np.ndarray,
    maxiter: int = 50,
    n_random_starts: int = 8,
    seed: int | None = None,
    random_range: Bounds = (-10.0, 10.0),
    bounds: Bounds = (-100.0, 100.0),
) -> dict[str, float]:
    """Фасадная оптимизация: пробует старт с текущих значений и несколько
    случайных стартов, возвращает и записывает в дерево лучший результат.

    Параметры:
      - maxiter — число итераций L-BFGS-B на один запуск;
      - n_random_starts — количество случайных стартов (в дополнение к
        старту с текущих значений узлов);
      - seed — зерно генератора для воспроизводимости случайных стартов;
      - random_range — диапазон, из которого равномерно берутся начальные
        значения параметров при случайных стартах;
      - bounds — границы значений параметров для оптимизатора.

    Лучший запуск выбирается по MSE производной дерева относительно f_target.
    Возвращает словарь name -> значение.
    """
    d_tree: Node = derivative_raw(node)
    param_nodes: list[Node] = get_params(d_tree)
    if not param_nodes:
        return {}

    keys: list[str]
    initial_params: np.ndarray
    keys, initial_params = _prepare_start(param_nodes)
    loss_and_grad: LossAndGradFn = _make_loss_and_grad_fn(
        d_tree, keys, x_grid, f_target
    )

    best_result: dict[str, float]
    best_loss: float
    best_result, best_loss = _run_minimize(
        loss_and_grad, keys, initial_params, maxiter, bounds
    )

    rng: np.random.Generator = np.random.default_rng(seed)
    low: float
    high: float
    low, high = random_range
    for _ in range(n_random_starts):
        start: np.ndarray = rng.uniform(low, high, size=len(param_nodes))
        candidate: dict[str, float]
        candidate_loss: float
        candidate, candidate_loss = _run_minimize(
            loss_and_grad, keys, start, maxiter, bounds
        )
        if candidate_loss < best_loss:
            best_result = candidate
            best_loss = candidate_loss

    _write_params(node, best_result)
    return best_result


def _prepare_start(param_nodes: list[Node]) -> tuple[list[str], np.ndarray]:
    """Собирает имена параметров и начальные значения из узлов дерева."""
    keys: list[str] = []
    initial_values: list[float] = []
    for param_node in param_nodes:
        assert param_node.name is not None
        keys.append(param_node.name)
        initial_values.append(
            param_node.value if param_node.value is not None else 1.0
        )
    return keys, np.array(initial_values, dtype=float)


def _make_loss_and_grad_fn(
    d_tree: Node,
    keys: list[str],
    x_grid: np.ndarray,
    f_target: np.ndarray,
) -> LossAndGradFn:
    """Создаёт функцию потерь и аналитического градиента по параметрам.

    MSE и градиент считаются за один прямой и один обратный проход по дереву
    (reverse-mode AD), поэтому L-BFGS-B не тратит D+1 вычислений на конечные
    разности.
    """
    n_params: int = len(keys)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        # Параметры могут входить в производную не все (например, аддитивная
        # константа a0), поэтому передаём словарь name -> значение, а не
        # позиционный массив.
        params_map: dict[str, float] = {
            key: float(val) for key, val in zip(keys, params)
        }
        loss: float
        grad: np.ndarray
        loss, grad = evaluate_mse_and_grad(
            d_tree, x_grid, keys, params_map, f_target
        )
        if not np.isfinite(loss) or not np.all(np.isfinite(grad)):
            return 1e12, np.zeros(n_params, dtype=float)
        return loss, grad

    return loss_and_grad


def _run_minimize(
    loss_and_grad: LossAndGradFn,
    keys: list[str],
    initial_params: np.ndarray,
    maxiter: int,
    bounds: Bounds,
) -> tuple[dict[str, float], float]:
    """Один запуск L-BFGS-B; возвращает словарь параметров и итоговый loss."""
    scipy_bounds: list[Bounds] = [bounds] * len(keys)
    res: Any = minimize(
        loss_and_grad,
        initial_params,
        method='L-BFGS-B',
        jac=True,
        bounds=scipy_bounds,
        options={'maxiter': maxiter},
    )
    result: dict[str, float] = {
        key: float(val) for key, val in zip(keys, res.x)
    }
    loss: float = float(res.fun)
    return result, loss


def _write_params(node: Node, result: dict[str, float]) -> None:
    """Записывает найденные значения в узлы дерева (для evaluate и печати)."""
    for param_node in collect_param_nodes(node):
        assert param_node.name is not None
        if param_node.name in result:
            param_node.value = result[param_node.name]
