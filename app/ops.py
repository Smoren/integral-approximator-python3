"""Реестр операций символьного дерева: арность и категории узлов."""

from __future__ import annotations

LEAF_OPS: tuple[str, ...] = ('x', 'const', 'param')
UNARY_OPS: tuple[str, ...] = ('sin', 'cos', 'exp', 'sqrt', 'ln')
BINARY_OPS: tuple[str, ...] = ('+', '-', '*', '/', '^')

OP_ARITY: dict[str, int] = {
    **{op: 0 for op in LEAF_OPS},
    **{op: 1 for op in UNARY_OPS},
    **{op: 2 for op in BINARY_OPS},
}

ALL_OPS: tuple[str, ...] = tuple(OP_ARITY)


def arity(op: str) -> int:
    """Возвращает арность операции (0 — лист, 1 — унарная, 2 — бинарная)."""
    if op not in OP_ARITY:
        raise ValueError(f"Неизвестная операция: {op}")
    return OP_ARITY[op]


def is_leaf(op: str) -> bool:
    """True, если операция — лист дерева."""
    return arity(op) == 0


def validate_node(op: str, left: object, right: object) -> None:
    """Проверяет арность операции и наличие нужных детей."""
    expected: int = arity(op)
    has_left: bool = left is not None
    has_right: bool = right is not None

    if expected == 0 and (has_left or has_right):
        raise ValueError(f"Лист {op!r} не должен иметь детей")
    if expected == 1 and (not has_left or has_right):
        raise ValueError(f"Унарная операция {op!r} должна иметь ровно одного левого ребёнка")
    if expected == 2 and (not has_left or not has_right):
        raise ValueError(f"Бинарная операция {op!r} должна иметь двух детей")
