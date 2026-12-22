"""Кроссовер и графтинг ветвей для генетического алгоритма."""

from __future__ import annotations

import numpy as np

from app.node import Node
from app.ops import is_leaf
from app.tree_ops import (
    Path,
    compose,
    get_at,
    iter_nodes,
    random_path,
)

Child = tuple[Node, dict[str, str]]


def graft(
    target: Node,
    donor: Node,
    rng: np.random.Generator,
    *,
    rename: bool = True,
    leaf_only: bool = False,
) -> tuple[Node, dict[str, str]]:
    """Заменяет случайный узел target на случайное поддерево donor.

    При rename=True параметры вставленной ветви, конфликтующие с target,
    переименовываются. Возвращает (новое дерево, карта переименований).
    """
    candidates: list[Path] = [
        path for path, node in iter_nodes(target) if not leaf_only or is_leaf(node.op)
    ]
    if not candidates:
        candidates = [()]
    path: Path = candidates[int(rng.integers(len(candidates)))]

    donor_nodes: list[Node] = [node for _, node in iter_nodes(donor)]
    source: Node = donor_nodes[int(rng.integers(len(donor_nodes)))]
    return compose(target, path, source, rename=rename)


def crossover(
    parent_a: Node,
    parent_b: Node,
    rng: np.random.Generator,
    *,
    rename: bool = True,
) -> tuple[Child, Child]:
    """Обмен случайными поддеревьями между двумя родителями.

    Возвращает двух потомков: (дерево, карта переименований) для каждого.
    """
    path_a: Path = random_path(parent_a, rng)
    path_b: Path = random_path(parent_b, rng)
    subtree_a: Node = get_at(parent_a, path_a)
    subtree_b: Node = get_at(parent_b, path_b)

    child_a: Child = compose(parent_a, path_a, subtree_b, rename=rename)
    child_b: Child = compose(parent_b, path_b, subtree_a, rename=rename)
    return child_a, child_b
