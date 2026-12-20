from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.node import Node


def is_constant(node: Node) -> bool:
    """True, если дерево не зависит от x (константы и параметры)."""
    if node.op == 'x':
        return False
    if node.op in ('const', 'param'):
        return True
    if node.left is not None and not is_constant(node.left):
        return False
    if node.right is not None and not is_constant(node.right):
        return False
    return True


def has_params(node: Node) -> bool:
    """True, если в дереве есть хотя бы один оптимизируемый параметр."""
    if node.op == 'param':
        return True
    if node.left is not None and has_params(node.left):
        return True
    if node.right is not None and has_params(node.right):
        return True
    return False


def get_constants(node: Node) -> list[Node]:
    """Собирает ссылки на все узлы-литералы 'const' в дереве."""
    result: list[Node] = []
    _collect_constants(node, result)
    return result


def get_params(node: Node) -> list[Node]:
    """Собирает уникальные по имени узлы-параметры в дереве.

    Порядок — по первому появлению при обходе дерева (стабильный,
    например для воспроизводимости случайных стартов по seed).
    """
    found: dict[str, Node] = {}
    _collect_params_unique(node, found)
    return list(found.values())


def collect_param_nodes(node: Node) -> list[Node]:
    """Собирает все узлы-параметры (включая повторы индексов)."""
    result: list[Node] = []
    _collect_all_params(node, result)
    return result


def stats(node: Node) -> tuple[int, int]:
    """Возвращает кортеж (общее_число_узлов, максимальная_глубина)."""
    if node.op in ('x', 'const', 'param'):
        return 1, 1
    assert node.left is not None
    l_nodes: int
    l_depth: int
    l_nodes, l_depth = stats(node.left)
    if node.right is None:
        return 1 + l_nodes, 1 + l_depth
    r_nodes: int
    r_depth: int
    r_nodes, r_depth = stats(node.right)
    return 1 + l_nodes + r_nodes, 1 + int(max(l_depth, r_depth))


def _collect_constants(node: Node, out: list[Node]) -> None:
    if node.op == 'const':
        out.append(node)
        return
    if node.left is not None:
        _collect_constants(node.left, out)
    if node.right is not None:
        _collect_constants(node.right, out)


def _collect_all_params(node: Node, out: list[Node]) -> None:
    if node.op == 'param':
        out.append(node)
        return
    if node.left is not None:
        _collect_all_params(node.left, out)
    if node.right is not None:
        _collect_all_params(node.right, out)


def _collect_params_unique(node: Node, found: dict[str, Node]) -> None:
    if node.op == 'param':
        assert node.name is not None
        found.setdefault(node.name, node)
        return
    if node.left is not None:
        _collect_params_unique(node.left, found)
    if node.right is not None:
        _collect_params_unique(node.right, found)
