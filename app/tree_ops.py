"""Функциональные операции редактирования символьного дерева.

Все операции возвращают новое дерево и не мутируют исходное.
Результат не разделяет узлы с исходным деревом: изменение результата
(например, запись значений параметров при оптимизации) безопасно.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import numpy as np

from app.analysis import get_params, is_constant, stats
from app.evaluate import evaluate
from app.node import Node
from app.ops import is_leaf

Path = tuple[str, ...]


def iter_nodes(node: Node, path: Path = ()) -> Iterator[tuple[Path, Node]]:
    """Обходит дерево в прямом порядке, возвращая (путь, узел)."""
    yield path, node
    if node.left is not None:
        yield from iter_nodes(node.left, path + ('left',))
    if node.right is not None:
        yield from iter_nodes(node.right, path + ('right',))


def random_path(node: Node, rng: np.random.Generator) -> Path:
    """Выбирает путь к случайному узлу дерева равновероятно."""
    paths: list[Path] = [path for path, _ in iter_nodes(node)]
    return paths[int(rng.integers(len(paths)))]


def get_at(node: Node, path: Path) -> Node:
    """Возвращает узел по пути из шагов 'left'/'right'."""
    current: Node = node
    for step in path:
        if step == 'left':
            assert current.left is not None
            current = current.left
        elif step == 'right':
            assert current.right is not None
            current = current.right
        else:
            raise ValueError(f"Неизвестный шаг пути: {step!r}")
    return current


def clone(node: Node) -> Node:
    """Глубокая копия поддерева."""
    left: Node | None = clone(node.left) if node.left is not None else None
    right: Node | None = clone(node.right) if node.right is not None else None
    return Node(node.op, left=left, right=right, value=node.value, name=node.name)


def replace_at(node: Node, path: Path, new_node: Node) -> Node:
    """Заменяет поддерево по пути на new_node.

    Возвращает полностью независимую копию: узлы на пути пересобираются,
    остальные поддеревья и new_node клонируются.
    """
    if not path:
        return clone(new_node)

    step, rest = path[0], path[1:]
    if step == 'left':
        assert node.left is not None
        new_left: Node = replace_at(node.left, rest, new_node)
        new_right: Node | None = clone(node.right) if node.right is not None else None
        return Node(node.op, left=new_left, right=new_right, value=node.value, name=node.name)
    if step == 'right':
        assert node.right is not None
        new_left = clone(node.left) if node.left is not None else None
        new_right = replace_at(node.right, rest, new_node)
        return Node(node.op, left=new_left, right=new_right, value=node.value, name=node.name)
    raise ValueError(f"Неизвестный шаг пути: {step!r}")


def size(node: Node) -> int:
    """Число узлов в дереве."""
    return int(stats(node)[0])


def depth(node: Node) -> int:
    """Глубина дерева (лист — 1)."""
    return int(stats(node)[1])


def const_value(node: Node) -> float | None:
    """Значение поддерева, не зависящего от x, либо None.

    Использует значения параметров из поля value (как после оптимизации).
    """
    if not is_constant(node):
        return None
    try:
        value: float = float(evaluate(node, np.array([0.0]))[0])
    except (ValueError, ZeroDivisionError):
        return None
    if not np.isfinite(value):
        return None
    return value


def inactive_paths(node: Node, tol: float = 1e-3) -> set[Path]:
    """Пути внутренних узлов неактивных ветвей.

    Ветвь считается неактивной, если она умножается на поддерево без x
    со значением по модулю <= tol. Возвращаются пути самого умножения,
    неактивного операнда и всех внутренних узлов внутри него.
    """
    result: set[Path] = set()
    _collect_inactive(node, (), False, tol, result)
    return result


def _collect_inactive(
    node: Node,
    path: Path,
    inactive: bool,
    tol: float,
    out: set[Path],
) -> None:
    if not is_leaf(node.op):
        if inactive:
            out.add(path)
        if node.op == '*':
            assert node.left is not None and node.right is not None
            left_value: float | None = const_value(node.left)
            right_value: float | None = const_value(node.right)
            if left_value is not None and abs(left_value) <= tol:
                out.add(path)
                _collect_inactive(node.right, path + ('right',), True, tol, out)
                _collect_inactive(node.left, path + ('left',), True, tol, out)
                return
            if right_value is not None and abs(right_value) <= tol:
                out.add(path)
                _collect_inactive(node.left, path + ('left',), True, tol, out)
                _collect_inactive(node.right, path + ('right',), True, tol, out)
                return

    if node.left is not None:
        _collect_inactive(node.left, path + ('left',), inactive, tol, out)
    if node.right is not None:
        _collect_inactive(node.right, path + ('right',), inactive, tol, out)


def _grid_constant_value(
    node: Node,
    x_grid: np.ndarray | None,
    tol: float,
) -> float | None:
    """Значение node, если оно константно структурно или на сетке x_grid."""
    if is_constant(node):
        return const_value(node)
    if x_grid is None:
        return None
    try:
        with np.errstate(divide='ignore', invalid='ignore'):
            values: np.ndarray = evaluate(node, x_grid)
    except (ValueError, ZeroDivisionError):
        return None
    return _grid_mean_if_constant(values, x_grid, tol)


def _grid_mean_if_constant(
    values: np.ndarray,
    x_grid: np.ndarray,
    tol: float,
) -> float | None:
    """Среднее значений, если они почти постоянны на сетке, иначе None.

    Защищено от переполнения при вычислении дисперсии очень больших значений.
    """
    if values.shape != x_grid.shape or not np.all(np.isfinite(values)):
        return None
    max_abs: float = float(np.max(np.abs(values))) if values.size else 0.0
    if max_abs > 1e100:
        # Слишком большие значения: не считаем ветвь константной, чтобы
        # std не переполнялся при возведении в квадрат.
        return None
    mean: float = float(np.mean(values))
    with np.errstate(over='ignore', invalid='ignore'):
        std: float = float(np.std(values))
    if not np.isfinite(std):
        return None
    scale: float = max(1.0, abs(mean), max_abs)
    if std <= tol * scale:
        return mean
    return None


def neutral_replacement(
    node: Node,
    tol: float = 1e-3,
    x_grid: np.ndarray | None = None,
) -> Node | None:
    """Возвращает узел-замену, если операция стала нейтральной после оптимизации.

    Проверяет операнды, ставшие константами (структурно или на сетке)
    со значениями около 0 или 1: T+0, T-0, T*1, T*0, T/1, T^1, T^0, 1^T,
    sin(0), cos(0), exp(0), ln(1), sqrt(0/1).
    """
    if is_leaf(node.op):
        return None

    if node.op in ('sin', 'cos', 'exp', 'ln', 'sqrt'):
        assert node.left is not None
        arg: float | None = _grid_constant_value(node.left, x_grid, tol)
        if arg is None:
            return None
        if node.op == 'sin' and abs(arg) <= tol:
            return Node('const', value=0.0)
        if node.op == 'cos' and abs(arg) <= tol:
            return Node('const', value=1.0)
        if node.op == 'exp' and abs(arg) <= tol:
            return Node('const', value=1.0)
        if node.op == 'ln' and abs(arg - 1.0) <= tol:
            return Node('const', value=0.0)
        if node.op == 'sqrt':
            if abs(arg) <= tol:
                return Node('const', value=0.0)
            if abs(arg - 1.0) <= tol:
                return Node('const', value=1.0)
        return None

    assert node.left is not None and node.right is not None
    left_val: float | None = _grid_constant_value(node.left, x_grid, tol)
    right_val: float | None = _grid_constant_value(node.right, x_grid, tol)

    if node.op == '+':
        if left_val is not None and abs(left_val) <= tol:
            return clone(node.right)
        if right_val is not None and abs(right_val) <= tol:
            return clone(node.left)
    elif node.op == '-':
        if right_val is not None and abs(right_val) <= tol:
            return clone(node.left)
    elif node.op == '*':
        if left_val is not None and abs(left_val) <= tol:
            return Node('const', value=0.0)
        if right_val is not None and abs(right_val) <= tol:
            return Node('const', value=0.0)
        if left_val is not None and abs(left_val - 1.0) <= tol:
            return clone(node.right)
        if right_val is not None and abs(right_val - 1.0) <= tol:
            return clone(node.left)
    elif node.op == '/':
        if left_val is not None and abs(left_val) <= tol:
            return Node('const', value=0.0)
        if right_val is not None and abs(right_val - 1.0) <= tol:
            return clone(node.left)
    elif node.op == '^':
        if right_val is not None and abs(right_val) <= tol:
            return Node('const', value=1.0)
        if right_val is not None and abs(right_val - 1.0) <= tol:
            return clone(node.left)
        if left_val is not None and abs(left_val - 1.0) <= tol:
            return Node('const', value=1.0)
    return None


def neutral_paths(
    node: Node,
    tol: float = 1e-3,
    x_grid: np.ndarray | None = None,
) -> set[Path]:
    """Пути внутренних узлов, которые можно нейтрально редуцировать."""
    result: set[Path] = set()
    for path, current in iter_nodes(node):
        if is_leaf(current.op):
            continue
        if neutral_replacement(current, tol, x_grid=x_grid) is not None:
            result.add(path)
    return result


def constant_paths(
    node: Node,
    x_grid: np.ndarray,
    tol: float = 1e-3,
) -> set[Path]:
    """Пути внутренних узлов, чьи значения почти постоянны на x_grid."""
    result: set[Path] = set()
    for path, current in iter_nodes(node):
        if is_leaf(current.op):
            continue
        try:
            with np.errstate(divide='ignore', invalid='ignore'):
                values: np.ndarray = evaluate(current, x_grid)
        except (ValueError, ZeroDivisionError):
            continue
        if _grid_mean_if_constant(values, x_grid, tol) is not None:
            result.add(path)
    return result


def apply_neutral_reductions(
    node: Node,
    tol: float = 1e-3,
    x_grid: np.ndarray | None = None,
) -> Node:
    """Детерминированно применяет нейтральные редукции ко всем узлам."""
    if is_leaf(node.op):
        return clone(node)
    left: Node | None = (
        apply_neutral_reductions(node.left, tol, x_grid=x_grid)
        if node.left is not None
        else None
    )
    right: Node | None = (
        apply_neutral_reductions(node.right, tol, x_grid=x_grid)
        if node.right is not None
        else None
    )
    current: Node = Node(
        node.op, left=left, right=right, value=node.value, name=node.name
    )
    replacement: Node | None = neutral_replacement(current, tol, x_grid=x_grid)
    if replacement is not None:
        return replacement
    return current


def collapse_constant_branches(
    node: Node,
    x_grid: np.ndarray,
    tol: float = 1e-3,
) -> Node:
    """Заменяет ветви, не зависящие от x, на оптимизируемые параметры.

    Берутся самые верхние константные ветви (внутрь не спускаемся).
    Значение нового параметра — среднее значение ветви на x_grid.
    """
    taken: set[str] = set(param_names(node))
    counter: list[int] = [1]

    def new_name() -> str:
        while f"p{counter[0]}" in taken:
            counter[0] += 1
        name: str = f"p{counter[0]}"
        taken.add(name)
        counter[0] += 1
        return name

    def process(current: Node, is_root: bool) -> Node:
        if is_leaf(current.op):
            return clone(current)
        if not is_root:
            try:
                with np.errstate(divide='ignore', invalid='ignore'):
                    values: np.ndarray = evaluate(current, x_grid)
            except (ValueError, ZeroDivisionError):
                values = np.empty(0)
            mean: float | None = _grid_mean_if_constant(values, x_grid, tol)
            if mean is not None:
                return Node('param', name=new_name(), value=mean)
        left: Node | None = (
            process(current.left, False) if current.left is not None else None
        )
        right: Node | None = (
            process(current.right, False) if current.right is not None else None
        )
        return Node(
            current.op, left=left, right=right, value=current.value, name=current.name
        )

    return process(node, True)


def param_values(node: Node) -> dict[str, float]:
    """Собирает значения всех параметров дерева из поля value."""
    result: dict[str, float] = {}
    for param_node in get_params(node):
        if param_node.name is not None and param_node.value is not None:
            result[param_node.name] = float(param_node.value)
    return result


def param_names(node: Node) -> list[str]:
    """Уникальные имена параметров в порядке первого появления."""
    names: list[str] = []
    for param_node in get_params(node):
        assert param_node.name is not None
        names.append(param_node.name)
    return names


def rename_params(node: Node, mapping: Mapping[str, str]) -> Node:
    """Возвращает копию дерева с переименованными параметрами."""
    if node.op == 'param':
        assert node.name is not None
        new_name: str = mapping.get(node.name, node.name)
        return Node('param', value=node.value, name=new_name)

    left: Node | None = rename_params(node.left, mapping) if node.left is not None else None
    right: Node | None = rename_params(node.right, mapping) if node.right is not None else None
    return Node(node.op, left=left, right=right, value=node.value, name=node.name)


def make_rename_map(source: Node, taken: set[str]) -> dict[str, str]:
    """Строит карту переименований параметров source, избегая имён из taken.

    Неизменённые имена в карту не попадают (в ней только реальные переименования).
    """
    mapping: dict[str, str] = {}
    used: set[str] = set(taken)
    for name in param_names(source):
        if name not in used:
            used.add(name)
            continue
        index: int = 1
        while f"{name}_{index}" in used:
            index += 1
        new_name: str = f"{name}_{index}"
        mapping[name] = new_name
        used.add(new_name)
    return mapping


def compose(
    target: Node,
    path: Path,
    source: Node,
    *,
    rename: bool = True,
) -> tuple[Node, dict[str, str]]:
    """Вставляет поддерево source в target вместо узла по пути path.

    При rename=True конфликтующие имена параметров source переименовываются,
    чтобы не слиться с параметрами target. Возвращает (новое дерево, карта
    переименований).
    """
    source_copy: Node = clone(source)
    rename_map: dict[str, str] = {}
    if rename:
        taken: set[str] = set(param_names(target))
        rename_map = make_rename_map(source_copy, taken)
        if rename_map:
            source_copy = rename_params(source_copy, rename_map)
    new_tree: Node = replace_at(target, path, source_copy)
    return new_tree, rename_map


def duplicate_at(
    target: Node,
    path: Path,
    op: str = '+',
    *,
    rename_duplicate: bool = True,
) -> tuple[Node, dict[str, str]]:
    """Дупликация гена: заменяет поддерево по пути на op(copy1, copy2).

    При rename_duplicate=True параметры второй копии переименовываются,
    чтобы копии стали независимыми. Возвращает (новое дерево, карта
    переименований).
    """
    subtree: Node = get_at(target, path)
    first: Node = clone(subtree)
    second: Node = clone(subtree)
    rename_map: dict[str, str] = {}
    if rename_duplicate:
        taken: set[str] = set(param_names(target))
        rename_map = make_rename_map(second, taken)
        if rename_map:
            second = rename_params(second, rename_map)
    new_subtree: Node = Node(op, left=first, right=second)
    new_tree: Node = replace_at(target, path, new_subtree)
    return new_tree, rename_map
