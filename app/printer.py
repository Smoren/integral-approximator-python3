from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.node import Node


def format_with_names(node: Node) -> str:
    """Строковое представление формулы, где параметры выводятся по имени."""
    return _format(node, use_param_values=False)


def format_with_values(node: Node) -> str:
    """Строковое представление формулы, где параметры выводятся по значению."""
    return _format(node, use_param_values=True)


def format_node(node: Node) -> str:
    """Строковое представление формулы с именами параметров (алиас)."""
    return format_with_names(node)


def _format(node: Node, use_param_values: bool) -> str:
    if node.op == 'x':
        return 'x'
    if node.op == 'const':
        if node.value is not None:
            return f"{node.value:.4f}"
        return 'const'
    if node.op == 'param':
        assert node.name is not None
        if use_param_values:
            if node.value is not None:
                return f"{node.value:.4f}"
            return node.name
        return node.name
    if node.right is None:
        assert node.left is not None
        return f"{node.op}({_format(node.left, use_param_values)})"
    assert node.left is not None
    left: str = _format(node.left, use_param_values)
    right: str = _format(node.right, use_param_values)
    return f"({left} {node.op} {right})"
