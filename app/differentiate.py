from __future__ import annotations

from app.analysis import is_constant
from app.node import Node
from app.simplify import simplify


def derivative(node: Node) -> Node:
    """Символьное дифференцирование по x с упрощением результата."""
    return simplify(derivative_raw(node))


def derivative_raw(node: Node) -> Node:
    """Символьное дифференцирование по x без упрощения."""
    if node.op == 'x':
        return Node('const', value=1.0)
    if node.op in ('const', 'param'):
        return Node('const', value=0.0)

    assert node.left is not None
    u: Node = node.left
    du: Node = derivative_raw(u)

    # Унарные правила дифференцирования
    if node.op == 'sin':
        return Node('*', Node('cos', left=u), du)
    if node.op == 'cos':
        return Node('*', Node('*', Node('const', value=-1.0), Node('sin', left=u)), du)
    if node.op == 'exp':
        return Node('*', Node('exp', left=u), du)
    if node.op == 'sqrt':
        # (sqrt(u))' = u' / (2 * sqrt(u))
        denom = Node('*', Node('const', value=2.0), Node('sqrt', left=u))
        return Node('/', du, denom)
    if node.op == 'ln':
        # (ln(u))' = u' / u
        return Node('/', du, u)

    assert node.right is not None
    v: Node = node.right
    dv: Node = derivative_raw(v)

    # Бинарные правила дифференцирования
    if node.op == '+':
        return Node('+', du, dv)
    if node.op == '-':
        return Node('-', du, dv)
    if node.op == '*':
        # (u * v)' = u'v + uv'
        return Node('+', Node('*', du, v), Node('*', u, dv))
    if node.op == '/':
        # (u / v)' = (u'v - uv') / v^2
        num = Node('-', Node('*', du, v), Node('*', u, dv))
        den = Node('*', v, v)
        return Node('/', num, den)
    if node.op == '^':
        if is_constant(v):
            # (u^v)' = v * u^(v - 1) * u'
            power = Node('^', u, Node('-', v, Node('const', value=1.0)))
            return Node('*', Node('*', v, power), du)
        if is_constant(u):
            # (u^v)' = u^v * ln(u) * v'
            return Node('*', Node('*', Node('^', u, v), Node('ln', left=u)), dv)
        # (u^v)' = u^v * (v' * ln(u) + v * u' / u)
        ln_u = Node('ln', left=u)
        return Node(
            '*',
            Node('^', u, v),
            Node('+', Node('*', dv, ln_u), Node('*', v, Node('/', du, u))),
        )

    raise ValueError(f"Неизвестная операция при дифференцировании: {node.op}")
