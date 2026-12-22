"""Автоматическое дифференцирование дерева по параметрам.

Реализованы прямой (forward-mode) и обратный (reverse-mode) режимы.
Семантика операций совпадает с app.evaluate: недопустимые значения
дают NaN/Inf, поэтому значения и градиенты согласованы.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from app.evaluate import resolve_param
from app.node import Node

Params = Mapping[str, float] | None


def evaluate_with_grad(
    node: Node,
    x: np.ndarray,
    param_names: Sequence[str],
    params: Params = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Вычисляет значение дерева и градиенты по параметрам за один обход.

    Возвращает (values, grads), где values имеет форму x, а grads — форму
    (len(param_names), x.size).
    """
    x_array: np.ndarray = np.asarray(x, dtype=float)
    index: dict[str, int] = {name: i for i, name in enumerate(param_names)}
    return _eval(
        node,
        x_array,
        params,
        index,
        len(param_names),
        int(x_array.size),
    )


def evaluate_mse_and_grad(
    node: Node,
    x: np.ndarray,
    param_names: Sequence[str],
    params: Params,
    f_target: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Возвращает MSE и градиент MSE по параметрам (обратный режим AD).

    Один прямой и один обратный проход по дереву: стоимость не зависит
    от числа параметров, в отличие от конечных разностей.
    """
    x_array: np.ndarray = np.asarray(x, dtype=float)
    n_points: int = int(x_array.size)
    index: dict[str, int] = {name: i for i, name in enumerate(param_names)}

    nodes: list[Node] = []
    left_idx: list[int] = []
    right_idx: list[int] = []

    def build(current: Node) -> int:
        li: int = build(current.left) if current.left is not None else -1
        ri: int = build(current.right) if current.right is not None else -1
        idx: int = len(nodes)
        nodes.append(current)
        left_idx.append(li)
        right_idx.append(ri)
        return idx

    root: int = build(node)

    # Прямой проход: значения всех узлов.
    values: list[np.ndarray] = []
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for i, current in enumerate(nodes):
            li, ri = left_idx[i], right_idx[i]
            if current.op == 'x':
                values.append(x_array)
            elif current.op == 'const':
                assert current.value is not None
                values.append(np.full(n_points, current.value, dtype=float))
            elif current.op == 'param':
                assert current.name is not None
                values.append(
                    np.full(n_points, resolve_param(current, params), dtype=float)
                )
            elif current.op == 'sin':
                values.append(np.sin(values[li]))
            elif current.op == 'cos':
                values.append(np.cos(values[li]))
            elif current.op == '+':
                values.append(values[li] + values[ri])
            elif current.op == '-':
                values.append(values[li] - values[ri])
            elif current.op == '*':
                values.append(values[li] * values[ri])
            elif current.op == 'exp':
                values.append(np.exp(values[li]))
            elif current.op == 'sqrt':
                values.append(np.sqrt(values[li]))
            elif current.op == 'ln':
                values.append(np.log(values[li]))
            elif current.op == '/':
                values.append(values[li] / values[ri])
            elif current.op == '^':
                values.append(np.power(values[li], values[ri]))
            else:
                raise ValueError(f"Неизвестная операция: {current.op}")

    pred: np.ndarray = values[root]
    diff: np.ndarray = pred - f_target
    mse: float = float(np.mean(diff * diff))

    # Обратный проход: adjoint — производная MSE по значению узла.
    adjoints: list[np.ndarray] = [
        np.zeros(n_points, dtype=float) for _ in nodes
    ]
    adjoints[root] = (2.0 / n_points) * diff
    grad: np.ndarray = np.zeros(len(param_names), dtype=float)

    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for i in range(len(nodes) - 1, -1, -1):
            current = nodes[i]
            a: np.ndarray = adjoints[i]
            if current.op in ('x', 'const'):
                continue
            if current.op == 'param':
                assert current.name is not None
                k: int | None = index.get(current.name)
                if k is not None:
                    grad[k] += float(np.sum(a))
                continue

            li, ri = left_idx[i], right_idx[i]
            l_val: np.ndarray = values[li]
            if current.op == 'sin':
                adjoints[li] += a * np.cos(l_val)
            elif current.op == 'cos':
                adjoints[li] += a * (-np.sin(l_val))
            elif current.op == 'exp':
                adjoints[li] += a * values[i]
            elif current.op == 'sqrt':
                adjoints[li] += a / (2.0 * values[i])
            elif current.op == 'ln':
                adjoints[li] += a / l_val
            else:
                r_val: np.ndarray = values[ri]
                if current.op == '+':
                    adjoints[li] += a
                    adjoints[ri] += a
                elif current.op == '-':
                    adjoints[li] += a
                    adjoints[ri] -= a
                elif current.op == '*':
                    adjoints[li] += a * r_val
                    adjoints[ri] += a * l_val
                elif current.op == '/':
                    adjoints[li] += a / r_val
                    adjoints[ri] += a * (-l_val / (r_val * r_val))
                elif current.op == '^':
                    d_l = r_val * np.power(l_val, r_val - 1.0)
                    d_r = values[i] * np.log(l_val)
                    adjoints[li] += a * d_l
                    adjoints[ri] += a * d_r
                else:
                    raise ValueError(f"Неизвестная операция: {current.op}")

    return mse, grad


def _eval(
    node: Node,
    x: np.ndarray,
    params: Params,
    index: dict[str, int],
    n_params: int,
    n_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Рекурсивно вычисляет значение и якобиан поддерева."""
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        return _eval_impl(node, x, params, index, n_params, n_points)


def _eval_impl(
    node: Node,
    x: np.ndarray,
    params: Params,
    index: dict[str, int],
    n_params: int,
    n_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Реализация прямого режима AD (вызывается под np.errstate)."""
    zeros: np.ndarray = np.zeros((n_params, n_points), dtype=float)

    if node.op == 'x':
        return x, zeros
    if node.op == 'const':
        assert node.value is not None
        return np.full(n_points, node.value, dtype=float), zeros
    if node.op == 'param':
        assert node.name is not None
        value: np.ndarray = np.full(
            n_points, resolve_param(node, params), dtype=float
        )
        grad: np.ndarray = zeros.copy()
        param_index: int | None = index.get(node.name)
        if param_index is not None:
            grad[param_index, :] = 1.0
        return value, grad

    assert node.left is not None
    l_val: np.ndarray
    l_grad: np.ndarray
    l_val, l_grad = _eval_impl(node.left, x, params, index, n_params, n_points)

    # Унарные операции
    if node.op == 'sin':
        return np.sin(l_val), np.cos(l_val)[None, :] * l_grad
    if node.op == 'cos':
        return np.cos(l_val), (-np.sin(l_val))[None, :] * l_grad
    if node.op == 'exp':
        value = np.exp(l_val)
        deriv = value
        term = np.where(l_grad == 0.0, 0.0, deriv[None, :] * l_grad)
        return value, term
    if node.op == 'sqrt':
        value = np.sqrt(l_val)
        deriv = 1.0 / (2.0 * value)
        term = np.where(l_grad == 0.0, 0.0, deriv[None, :] * l_grad)
        return value, term
    if node.op == 'ln':
        value = np.log(l_val)
        deriv = 1.0 / l_val
        term = np.where(l_grad == 0.0, 0.0, deriv[None, :] * l_grad)
        return value, term

    assert node.right is not None
    r_val: np.ndarray
    r_grad: np.ndarray
    r_val, r_grad = _eval_impl(node.right, x, params, index, n_params, n_points)

    # Бинарные операции
    if node.op == '+':
        return l_val + r_val, l_grad + r_grad
    if node.op == '-':
        return l_val - r_val, l_grad - r_grad
    if node.op == '*':
        return (
            l_val * r_val,
            r_val[None, :] * l_grad + l_val[None, :] * r_grad,
        )
    if node.op == '/':
        div_val: np.ndarray = l_val / r_val
        d_l: np.ndarray = 1.0 / r_val
        d_r: np.ndarray = -l_val / (r_val * r_val)
        term_l: np.ndarray = np.where(
            l_grad == 0.0, 0.0, d_l[None, :] * l_grad
        )
        term_r: np.ndarray = np.where(
            r_grad == 0.0, 0.0, d_r[None, :] * r_grad
        )
        return div_val, term_l + term_r
    if node.op == '^':
        pow_val: np.ndarray = np.power(l_val, r_val)
        d_l = r_val * np.power(l_val, r_val - 1.0)
        d_r = pow_val * np.log(l_val)
        term_l = np.where(l_grad == 0.0, 0.0, d_l[None, :] * l_grad)
        term_r = np.where(r_grad == 0.0, 0.0, d_r[None, :] * r_grad)
        return pow_val, term_l + term_r

    raise ValueError(f"Неизвестная операция: {node.op}")
