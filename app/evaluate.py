from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from app.node import Node

Params = Mapping[str, float] | None


def evaluate(node: Node, x: np.ndarray, params: Params = None) -> np.ndarray:
    """Векторизованное вычисление значения дерева на массиве точек x.

    Для узлов 'param' значения берутся из params — словаря name -> значение.
    Если params не передан, используется начальное значение из узла.
    Семантика совпадает с обычной математикой: недопустимые значения дают
    NaN/Inf (без предупреждений numpy), а не подменяются abs/clip.
    """
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        return _evaluate(node, x, params)


def _evaluate(node: Node, x: np.ndarray, params: Params) -> np.ndarray:
    """Рекурсивная реализация evaluate (вызывается под np.errstate)."""
    if node.op == 'x':
        return x
    if node.op == 'const':
        assert node.value is not None
        return np.full_like(x, node.value, dtype=float)
    if node.op == 'param':
        return np.full_like(x, resolve_param(node, params), dtype=float)

    assert node.left is not None
    l_val: np.ndarray = _evaluate(node.left, x, params)

    # Унарные операции
    if node.op == 'sin':
        return np.sin(l_val)
    if node.op == 'cos':
        return np.cos(l_val)
    if node.op == 'exp':
        return np.exp(l_val)
    if node.op == 'sqrt':
        return np.sqrt(l_val)
    if node.op == 'ln':
        return np.log(l_val)

    assert node.right is not None
    r_val: np.ndarray = _evaluate(node.right, x, params)

    # Бинарные операции
    if node.op == '+':
        return l_val + r_val
    if node.op == '-':
        return l_val - r_val
    if node.op == '*':
        return l_val * r_val
    if node.op == '/':
        return l_val / r_val
    if node.op == '^':
        return np.power(l_val, r_val)

    raise ValueError(f"Неизвестная операция: {node.op}")


def resolve_param(node: Node, params: Params) -> float:
    """Возвращает значение параметра из params или сохранённое начальное."""
    assert node.name is not None
    if params is None:
        if node.value is None:
            raise ValueError(f"Не задано значение параметра {node.name!r}")
        return float(node.value)
    if node.name not in params:
        raise KeyError(f"Нет значения для параметра {node.name!r}")
    return float(params[node.name])
