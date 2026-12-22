from __future__ import annotations

import numpy as np

from app.analysis import has_params, is_constant
from app.evaluate import evaluate
from app.node import Node


def simplify(node: Node) -> Node:
    """Возвращает упрощённое дерево: свёртка литералов и нейтральные элементы."""
    if node.op in ('x', 'const', 'param'):
        return node

    assert node.left is not None
    left: Node = simplify(node.left)
    if node.right is None:
        result: Node = Node(node.op, left=left)
        if is_constant(result) and not has_params(result):
            return _fold_constant(result)
        return result

    right: Node = simplify(node.right)
    result = Node(node.op, left=left, right=right)

    if is_constant(result) and not has_params(result):
        return _fold_constant(result)

    if node.op == '+':
        if _is_number(left, 0.0):
            return right
        if _is_number(right, 0.0):
            return left

    elif node.op == '-':
        if _is_number(right, 0.0):
            return left
        if _is_number(left, 0.0):
            return Node('*', Node('const', value=-1.0), right)

    elif node.op == '*':
        if _is_number(left, 0.0) or _is_number(right, 0.0):
            return Node('const', value=0.0)
        # Раскрываем вложенные произведения и объединяем числовые множители
        factors: list[Node] = []
        _collect_mul_factors(result, factors)
        coef: float = 1.0
        rest: list[Node] = []
        for factor in factors:
            if factor.op == 'const':
                assert factor.value is not None
                coef *= factor.value
            else:
                rest.append(factor)
        if coef == 0.0:
            return Node('const', value=0.0)
        if not rest:
            return Node('const', value=coef)
        if coef != 1.0:
            rest.insert(0, Node('const', value=coef))
        product: Node = rest[0]
        for factor in rest[1:]:
            product = Node('*', left=product, right=factor)
        return product

    elif node.op == '/':
        if _is_number(left, 0.0):
            return Node('const', value=0.0)
        if _is_number(right, 1.0):
            return left

    elif node.op == '^':
        if _is_number(right, 0.0):
            return Node('const', value=1.0)
        if _is_number(right, 1.0):
            return left
        if _is_number(left, 1.0):
            return Node('const', value=1.0)

    return result


def _collect_mul_factors(node: Node, factors: list[Node]) -> None:
    """Собирает множители произведения, раскрывая вложенные '*'."""
    if node.op == '*':
        assert node.left is not None and node.right is not None
        _collect_mul_factors(node.left, factors)
        _collect_mul_factors(node.right, factors)
    else:
        factors.append(node)


def _is_number(node: Node, value: float) -> bool:
    """True, если узел — константа с указанным значением."""
    return node.op == 'const' and node.value == value


def _fold_constant(node: Node) -> Node:
    """Свёртка константного поддерева в один узел-константу."""
    if node.op == 'const':
        return node
    folded: float = float(evaluate(node, np.array([0.0]))[0])
    if not np.isfinite(folded):
        # Недопустимое выражение (например, ln(-1)) не сворачиваем в nan.
        return node
    return Node('const', value=folded)
