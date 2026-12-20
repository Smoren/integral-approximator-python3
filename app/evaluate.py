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
    """
    if node.op == 'x':
        return x
    if node.op == 'const':
        assert node.value is not None
        return np.full_like(x, node.value, dtype=float)
    if node.op == 'param':
        return np.full_like(x, resolve_param(node, params), dtype=float)

    assert node.left is not None
    l_val: np.ndarray = evaluate(node.left, x, params)

    # Унарные операции (с защитой от NaN и переполнения)
    if node.op == 'sin':
        return np.sin(l_val)
    if node.op == 'cos':
        return np.cos(l_val)
    if node.op == 'exp':
        return np.exp(np.clip(l_val, -20.0, 20.0))
    if node.op == 'sqrt':
        return np.sqrt(np.abs(l_val) + 1e-12)
    if node.op == 'ln':
        return np.log(np.abs(l_val) + 1e-12)

    assert node.right is not None
    r_val: np.ndarray = evaluate(node.right, x, params)

    # Бинарные операции
    if node.op == '+':
        return l_val + r_val
    if node.op == '-':
        return l_val - r_val
    if node.op == '*':
        return l_val * r_val
    if node.op == '/':
        # Защищенное деление от деления на ноль
        return np.where(np.abs(r_val) > 1e-8, l_val / r_val, 1.0)
    if node.op == '^':
        # Основание берём по модулю (как в sqrt/ln), а знак для
        # отрицательного основания восстанавливаем через cos(pi * v):
        # при целом v это даёт (-1)^v, а по v функция остаётся гладкой,
        # что важно для оптимизации констант
        base = np.abs(l_val) + 1e-12
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            res = np.power(base, np.clip(r_val, -20.0, 20.0))
        sign = np.where(l_val < 0, np.cos(np.pi * r_val), 1.0)
        res = res * sign
        return np.where(np.isnan(res), 0.0, res)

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
