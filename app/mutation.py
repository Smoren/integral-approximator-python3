"""Операторы мутации символьного дерева для генетического алгоритма.

Все операторы возвращают (новое дерево, карта переименований параметров)
и не мутируют исходное дерево. Карта переименований пуста, если новые
имена параметров не появились.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from app.node import Node
from app.ops import BINARY_OPS, UNARY_OPS, is_leaf
from app.tree_ops import (
    Path,
    clone,
    constant_paths,
    depth,
    duplicate_at,
    get_at,
    inactive_paths,
    iter_nodes,
    neutral_paths,
    neutral_replacement,
    param_names,
    random_path,
    replace_at,
    size,
)

# Оператор мутации: принимает дерево и генератор, возвращает (дерево, карта).
MutationOp = Callable[[Node, np.random.Generator], tuple[Node, dict[str, str]]]
# Фабрика листа: принимает дерево и генератор, возвращает новый лист.
LeafFactory = Callable[[Node, np.random.Generator], Node]


@dataclass
class MutationConfig:
    """Настройки случайной мутации."""

    weights: dict[str, float] = field(
        default_factory=lambda: {
            'mutate_leaf': 1.0,
            'insert_operation': 1.0,
            'reduce_branch': 1.0,
            'reduce_node': 1.0,
            'duplicate_gene': 1.0,
        }
    )
    value_range: tuple[float, float] = (-5.0, 5.0)
    duplicate_ops: tuple[str, ...] = ('+', '*')
    unary_ops: tuple[str, ...] = UNARY_OPS
    binary_ops: tuple[str, ...] = ('+', '-', '*', '/')
    rename_duplicate: bool = True
    max_size: int | None = None
    max_depth: int | None = None
    max_attempts: int = 10
    # Порог «почти нулевого» множителя и бонус при выборе неактивной ветви
    # для редукции (ветвь, умножаемая на число, близкое к нулю).
    zero_tolerance: float = 1e-3
    inactive_boost: float = 5.0
    # Пороги нейтральных элементов (0/1) и константных по x ветвей;
    # x_grid нужен, чтобы распознавать ветви, переставшие зависеть от x.
    neutral_tolerance: float = 1e-3
    constant_tolerance: float = 1e-3
    x_grid: np.ndarray | None = None
    # Необязательная фабрика листьев (например, для дискретных значений).
    leaf_factory: LeafFactory | None = None


def random_leaf(
    tree: Node,
    rng: np.random.Generator,
    *,
    value_range: tuple[float, float] = (-5.0, 5.0),
    allow_param: bool = True,
    leaf_factory: LeafFactory | None = None,
) -> Node:
    """Создаёт случайный лист, не конфликтующий по имени с параметрами tree."""
    if leaf_factory is not None:
        return leaf_factory(tree, rng)
    kinds: list[str] = ['x', 'const'] + (['param'] if allow_param else [])
    kind: str = kinds[int(rng.integers(len(kinds)))]
    if kind == 'x':
        return Node('x')
    if kind == 'const':
        return Node('const', value=float(rng.uniform(*value_range)))

    taken: set[str] = set(param_names(tree))
    index: int = 1
    while f"p{index}" in taken:
        index += 1
    return Node('param', name=f"p{index}", value=float(rng.uniform(*value_range)))


def mutate_leaf(
    tree: Node,
    rng: np.random.Generator,
    *,
    value_range: tuple[float, float] = (-5.0, 5.0),
    allow_param: bool = True,
    leaf_factory: LeafFactory | None = None,
) -> tuple[Node, dict[str, str]]:
    """Точечная мутация листа: заменяет случайный лист другим листом."""
    leaves: list[Path] = [path for path, node in iter_nodes(tree) if is_leaf(node.op)]
    path: Path = leaves[int(rng.integers(len(leaves)))]
    new_leaf: Node = random_leaf(
        tree,
        rng,
        value_range=value_range,
        allow_param=allow_param,
        leaf_factory=leaf_factory,
    )
    return replace_at(tree, path, new_leaf), {}


def insert_operation(
    tree: Node,
    rng: np.random.Generator,
    *,
    unary_ops: tuple[str, ...] = UNARY_OPS,
    binary_ops: tuple[str, ...] = ('+', '-', '*', '/'),
    value_range: tuple[float, float] = (-5.0, 5.0),
    allow_param: bool = True,
    leaf_factory: LeafFactory | None = None,
) -> tuple[Node, dict[str, str]]:
    """Вставляет новую операцию в середину дерева.

    Случайный узел оборачивается унарной операцией либо бинарной операцией
    с новым случайным листом-соседом.
    """
    path: Path = random_path(tree, rng)
    subtree: Node = get_at(tree, path)

    use_unary: bool = bool(unary_ops) and (not binary_ops or rng.random() < 0.5)
    if use_unary:
        op: str = unary_ops[int(rng.integers(len(unary_ops)))]
        wrapper: Node = Node(op, left=subtree)
    else:
        op = binary_ops[int(rng.integers(len(binary_ops)))]
        sibling: Node = random_leaf(
            tree,
            rng,
            value_range=value_range,
            allow_param=allow_param,
            leaf_factory=leaf_factory,
        )
        if rng.random() < 0.5:
            wrapper = Node(op, left=subtree, right=sibling)
        else:
            wrapper = Node(op, left=sibling, right=subtree)
    return replace_at(tree, path, wrapper), {}


def _choose_weighted_path(
    paths: list[Path],
    rng: np.random.Generator,
    boosted: set[Path],
    boost: float,
) -> Path:
    """Выбирает путь с весом boost для путей из boosted, иначе 1."""
    if boost <= 1.0 or not boosted:
        return paths[int(rng.integers(len(paths)))]
    weights: np.ndarray = np.array(
        [boost if path in boosted else 1.0 for path in paths], dtype=float
    )
    weights /= weights.sum()
    return paths[int(rng.choice(len(paths), p=weights))]


def reduce_branch(
    tree: Node,
    rng: np.random.Generator,
    *,
    value_range: tuple[float, float] = (-5.0, 5.0),
    allow_param: bool = True,
    zero_tolerance: float = 1e-3,
    inactive_boost: float = 5.0,
    constant_tolerance: float = 1e-3,
    x_grid: np.ndarray | None = None,
    leaf_factory: LeafFactory | None = None,
) -> tuple[Node, dict[str, str]]:
    """Редукция целой ветви: заменяет случайное внутреннее поддерево листом.

    Неактивные ветви (умножаемые на число, близкое к нулю) и ветви,
    переставшие зависеть от x, выбираются с повышенной вероятностью.
    """
    internal: list[Path] = [
        path for path, node in iter_nodes(tree) if not is_leaf(node.op)
    ]
    if not internal:
        return clone(tree), {}
    boosted: set[Path] = inactive_paths(tree, zero_tolerance)
    if x_grid is not None:
        boosted |= constant_paths(tree, x_grid, constant_tolerance)
    path: Path = _choose_weighted_path(internal, rng, boosted, inactive_boost)
    leaf: Node = random_leaf(
        tree,
        rng,
        value_range=value_range,
        allow_param=allow_param,
        leaf_factory=leaf_factory,
    )
    return replace_at(tree, path, leaf), {}


def reduce_node(
    tree: Node,
    rng: np.random.Generator,
    *,
    zero_tolerance: float = 1e-3,
    inactive_boost: float = 5.0,
    neutral_tolerance: float = 1e-3,
    constant_tolerance: float = 1e-3,
    x_grid: np.ndarray | None = None,
) -> tuple[Node, dict[str, str]]:
    """Редукция операции: заменяет случайный внутренний узел одним из детей.

    Приоритетно выбираются неактивные ветви, нейтральные элементы
    (0/1 после оптимизации) и ветви, переставшие зависеть от x. Если для
    выбранного узла есть нейтральная замена (T+0, T*1, sin(0) и т.п.),
    применяется она.
    """
    internal: list[Path] = [
        path for path, node in iter_nodes(tree) if not is_leaf(node.op)
    ]
    if not internal:
        return clone(tree), {}
    boosted: set[Path] = inactive_paths(tree, zero_tolerance)
    boosted |= neutral_paths(tree, neutral_tolerance, x_grid=x_grid)
    if x_grid is not None:
        boosted |= constant_paths(tree, x_grid, constant_tolerance)
    path: Path = _choose_weighted_path(internal, rng, boosted, inactive_boost)
    node: Node = get_at(tree, path)
    replacement: Node | None = neutral_replacement(
        node, neutral_tolerance, x_grid=x_grid
    )
    if replacement is not None:
        return replace_at(tree, path, replacement), {}
    children: list[Node] = [child for child in (node.left, node.right) if child is not None]
    child: Node = children[int(rng.integers(len(children)))]
    return replace_at(tree, path, child), {}


def duplicate_gene(
    tree: Node,
    rng: np.random.Generator,
    *,
    allowed_ops: tuple[str, ...] = ('+', '*'),
    rename_duplicate: bool = True,
) -> tuple[Node, dict[str, str]]:
    """Дупликация гена: T -> op(T, copy(T)) в случайном узле дерева."""
    path: Path = random_path(tree, rng)
    op: str = allowed_ops[int(rng.integers(len(allowed_ops)))]
    return duplicate_at(tree, path, op, rename_duplicate=rename_duplicate)


def _fits_limits(tree: Node, config: MutationConfig) -> bool:
    """Проверяет, укладывается ли дерево в заданные лимиты размера и глубины."""
    if config.max_size is not None and size(tree) > config.max_size:
        return False
    if config.max_depth is not None and depth(tree) > config.max_depth:
        return False
    return True


def mutate(
    tree: Node,
    rng: np.random.Generator,
    config: MutationConfig | None = None,
) -> tuple[Node, dict[str, str]]:
    """Применяет случайный оператор мутации с учётом лимитов.

    Если за max_attempts не удалось получить дерево в пределах лимитов,
    возвращает копию исходного дерева без изменений.
    """
    cfg: MutationConfig = config or MutationConfig()
    names: list[str] = list(cfg.weights)
    weights: np.ndarray = np.array([cfg.weights[name] for name in names], dtype=float)
    weights = weights / weights.sum()

    last_result: tuple[Node, dict[str, str]] = (clone(tree), {})
    for _ in range(cfg.max_attempts):
        name: str = names[int(rng.choice(len(names), p=weights))]
        result: tuple[Node, dict[str, str]]
        if name == 'mutate_leaf':
            result = mutate_leaf(
                tree,
                rng,
                value_range=cfg.value_range,
                leaf_factory=cfg.leaf_factory,
            )
        elif name == 'insert_operation':
            result = insert_operation(
                tree,
                rng,
                unary_ops=cfg.unary_ops,
                binary_ops=cfg.binary_ops,
                value_range=cfg.value_range,
                leaf_factory=cfg.leaf_factory,
            )
        elif name == 'reduce_branch':
            result = reduce_branch(
                tree,
                rng,
                value_range=cfg.value_range,
                zero_tolerance=cfg.zero_tolerance,
                inactive_boost=cfg.inactive_boost,
                constant_tolerance=cfg.constant_tolerance,
                x_grid=cfg.x_grid,
                leaf_factory=cfg.leaf_factory,
            )
        elif name == 'reduce_node':
            result = reduce_node(
                tree,
                rng,
                zero_tolerance=cfg.zero_tolerance,
                inactive_boost=cfg.inactive_boost,
                neutral_tolerance=cfg.neutral_tolerance,
                constant_tolerance=cfg.constant_tolerance,
                x_grid=cfg.x_grid,
            )
        elif name == 'duplicate_gene':
            result = duplicate_gene(
                tree,
                rng,
                allowed_ops=cfg.duplicate_ops,
                rename_duplicate=cfg.rename_duplicate,
            )
        else:
            raise ValueError(f"Неизвестный оператор мутации: {name!r}")

        if _fits_limits(result[0], cfg):
            return result
        last_result = result

    return clone(tree), {}
