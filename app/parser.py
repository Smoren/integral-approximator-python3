"""Парсер строкового представления функции в дерево Node.

Поддерживает:
  - переменную x;
  - числа (включая 1e-3, .5, 2.) — фиксированные литералы ('const');
  - именованные параметры (любые идентификаторы кроме x и функций),
    например a*x^2 + b; повторное имя означает тот же параметр ('param');
  - унарные функции sin, cos, exp, sqrt, ln;
  - бинарные операции +, -, *, / и степень ^ (или **);
  - скобки и унарные + / -.

Приоритеты: унарный минус > ^ > * / > + -.
Степень правоассоциативна: 2^3^2 = 2^(3^2).
Пример: parse("sin(x) + 2 * cos(x) / (x - 1) + x^2")
"""

from __future__ import annotations

import re

from app.node import Node

# Токен: (тип, значение, позиция в строке)
Token = tuple[str, str | None, int]

FUNCTIONS: tuple[str, ...] = ('sin', 'cos', 'exp', 'sqrt', 'ln')

_NUMBER_RE: re.Pattern[str] = re.compile(r'(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?')
_IDENT_RE: re.Pattern[str] = re.compile(r'[A-Za-z_][A-Za-z_0-9]*')


def tokenize(expr: str) -> list[Token]:
    """Разбивает строку на токены вида (тип, значение, позиция)."""
    tokens: list[Token] = []
    pos: int = 0
    n: int = len(expr)

    while pos < n:
        ch = expr[pos]

        if ch.isspace():
            pos += 1
            continue

        if ch.isdigit() or ch == '.':
            match: re.Match[str] | None = _NUMBER_RE.match(expr, pos)
            if match is None:
                raise ValueError(f"Некорректное число в позиции {pos}")
            tokens.append(('NUMBER', match.group(), pos))
            pos = match.end()
            continue

        if ch.isalpha() or ch == '_':
            ident_match: re.Match[str] | None = _IDENT_RE.match(expr, pos)
            assert ident_match is not None
            tokens.append(('IDENT', ident_match.group(), pos))
            pos = ident_match.end()
            continue

        if ch == '*' and pos + 1 < n and expr[pos + 1] == '*':
            tokens.append(('OP', '^', pos))
            pos += 2
            continue

        if ch in '+-*/^':
            tokens.append(('OP', ch, pos))
            pos += 1
            continue

        if ch == '(':
            tokens.append(('LPAREN', ch, pos))
            pos += 1
            continue

        if ch == ')':
            tokens.append(('RPAREN', ch, pos))
            pos += 1
            continue

        raise ValueError(f"Неожиданный символ {ch!r} в позиции {pos}")

    tokens.append(('EOF', None, n))
    return tokens


class _Parser:
    """Рекурсивный спуск по списку токенов."""

    tokens: list[Token]
    pos: int

    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _new_param(self, name: str) -> Node:
        """Создаёт узел-параметр с заданным именем."""
        return Node('param', value=1.0, name=name)

    def peek(self) -> Token:
        return self.tokens[self.pos]

    def consume(self) -> Token:
        tok: Token = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, expected_type: str, message: str) -> Token:
        tok: Token = self.peek()
        if tok[0] != expected_type:
            raise ValueError(f"{message} (позиция {tok[2]})")
        return self.consume()

    def _is_op(self, ops: str) -> bool:
        tok: Token = self.peek()
        return tok[0] == 'OP' and tok[1] is not None and tok[1] in ops

    def parse(self) -> Node:
        node: Node = self.parse_expr()
        tok: Token = self.peek()
        if tok[0] != 'EOF':
            raise ValueError(f"Лишний токен {tok[1]!r} в позиции {tok[2]}")
        return node

    def parse_expr(self) -> Node:
        node: Node = self.parse_term()
        while self._is_op('+-'):
            op_tok: Token = self.consume()
            assert op_tok[1] is not None
            right: Node = self.parse_term()
            node = Node(op_tok[1], left=node, right=right)
        return node

    def parse_term(self) -> Node:
        node: Node = self.parse_unary()
        while self._is_op('*/'):
            op_tok: Token = self.consume()
            assert op_tok[1] is not None
            right: Node = self.parse_unary()
            node = Node(op_tok[1], left=node, right=right)
        return node

    def parse_unary(self) -> Node:
        tok: Token = self.peek()
        if tok[0] == 'OP' and tok[1] == '-':
            self.consume()
            operand: Node = self.parse_unary()
            return Node('*', Node('const', value=-1.0), operand)
        if tok[0] == 'OP' and tok[1] == '+':
            self.consume()
            return self.parse_unary()
        return self.parse_power()

    def parse_power(self) -> Node:
        node: Node = self.parse_primary()
        if self._is_op('^'):
            self.consume()
            exponent: Node = self.parse_unary()
            return Node('^', left=node, right=exponent)
        return node

    def parse_primary(self) -> Node:
        tok: Token = self.peek()

        if tok[0] == 'NUMBER':
            self.consume()
            assert tok[1] is not None
            return Node('const', value=float(tok[1]))

        if tok[0] == 'IDENT':
            assert tok[1] is not None
            name: str = tok[1]
            self.consume()

            if name == 'x':
                return Node('x')

            if name in FUNCTIONS:
                self.expect('LPAREN', f"После {name} ожидалась '('")
                arg: Node = self.parse_expr()
                self.expect('RPAREN', f"Не закрыта скобка после аргумента {name}")
                return Node(name, left=arg)

            return self._new_param(name=name)

        if tok[0] == 'LPAREN':
            self.consume()
            node: Node = self.parse_expr()
            self.expect('RPAREN', "Ожидалась закрывающая скобка")
            return node

        if tok[0] == 'EOF':
            raise ValueError(f"Неожиданный конец выражения (позиция {tok[2]})")

        raise ValueError(f"Неожиданный токен {tok[1]!r} в позиции {tok[2]}")


def parse(expr: str) -> Node:
    """Преобразует строку с формулой в дерево Node."""
    if not isinstance(expr, str):
        raise TypeError("Ожидалась строка")
    if not expr.strip():
        raise ValueError("Пустое выражение")
    return _Parser(tokenize(expr)).parse()
