from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Node:
    """Узел символьного дерева (только данные).

    Допустимые op:
      - листья: 'x', 'const' (фиксированный литерал),
        'param' (оптимизируемый именованный параметр; name обязателен)
      - унарные: 'sin', 'cos', 'exp', 'sqrt', 'ln'
      - бинарные: '+', '-', '*', '/', '^'

    Алгоритмы вынесены в отдельные модули:
      - app.evaluate: вычисление значения;
      - app.differentiate: символьное дифференцирование;
      - app.simplify: упрощение;
      - app.analysis: анализ дерева;
      - app.optimize: подгонка параметров;
      - app.printer: строковое представление.
    """

    op: str
    left: Node | None = None
    right: Node | None = None
    value: float | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if self.value is not None:
            self.value = float(self.value)
        if self.op == 'param' and not self.name:
            raise ValueError("Параметр 'param' должен иметь непустое имя")
        from app.ops import validate_node

        validate_node(self.op, self.left, self.right)

    def __str__(self) -> str:
        """Строковое представление формулы с именами параметров."""
        from app.printer import format_with_names

        return format_with_names(self)
