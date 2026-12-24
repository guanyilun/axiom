"""Shape-preserving operations for fixed-size Lean expressions."""

import ast
from builtins import sum as builtins_sum


def _shape(x):
    return () if isinstance(x, str) else tuple(_shape(y) for y in x)


def _map_binary(op, a, b):
    if isinstance(a, str) and isinstance(b, str):
        return f"({a} {op} {b})"
    if isinstance(a, str):
        return tuple(_map_binary(op, a, y) for y in b)
    if isinstance(b, str):
        return tuple(_map_binary(op, x, b) for x in a)
    if len(a) != len(b) or _shape(a) != _shape(b):
        raise ValueError("array operands must have exactly matching shapes")
    return tuple(_map_binary(op, x, y) for x, y in zip(a, b, strict=True))


def _dot(a, b):
    if len(a) != len(b):
        raise ValueError("inner dimensions differ")
    return "(" + " + ".join(f"({x} * {y})" for x, y in zip(a, b, strict=True)) + ")"


def matmul(a, b):
    if not isinstance(a, tuple) or not isinstance(b, tuple) or not a or not b:
        raise TypeError("matrix multiplication requires nonempty array operands")
    if isinstance(a[0], tuple):
        return tuple(matmul(row, b) for row in a)
    if isinstance(b[0], tuple):
        return tuple(_dot(a, col) for col in zip(*b, strict=True))
    return _dot(a, b)


def binary(op, a, b, exponent=None, obligations=None):
    if isinstance(op, ast.MatMult):
        return matmul(a, b)
    if isinstance(op, ast.Pow):
        if type(exponent) is not int or exponent < 0:
            raise ValueError("power requires a nonnegative integer exponent")
        return _map_binary_power(a, exponent)
    symbols = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
    symbol = symbols.get(type(op))
    if symbol is None:
        raise ValueError("unsupported binary operator")
    if symbol == "/" and obligations is not None:

        def require_nonzero(x):
            if isinstance(x, str):
                obligations.append(f"{x} ≠ 0")
            else:
                for item in x:
                    require_nonzero(item)

        require_nonzero(b)
    return _map_binary(symbol, a, b)


def _map_binary_power(a, n):
    if isinstance(a, str):
        return f"({a} ^ {n})"
    return tuple(_map_binary_power(x, n) for x in a)


def negate(a):
    if isinstance(a, str):
        return f"(-{a})"
    return tuple(negate(x) for x in a)


def reduce_sum(a):
    if isinstance(a, str):
        return a
    return "(" + " + ".join(reduce_sum(x) for x in a) + ")"


def symbolic(value) -> bool:
    """Whether a frontend is recording operations on this value.

    Symbolic values provide _axiom_sum, _axiom_apply(name, args) and
    _axiom_length, and record arithmetic through Python's operators.
    """
    return hasattr(value, "_axiom_sum")


def size(values):
    """The number of entries of a vector, symbolic while recording."""
    if symbolic(values):
        return values._axiom_length()
    return len(values)


def sum(values):
    """Sum a runtime vector or matrix without requiring NumPy."""
    if symbolic(values):
        return values._axiom_sum()
    if hasattr(values, "shape"):
        if len(values.shape) not in (1, 2):
            raise ValueError("expected a vector or matrix")
        values = values.tolist()
    if not isinstance(values, (list, tuple)):
        raise TypeError("expected a vector or matrix")
    if not values:
        return 0
    if isinstance(values[0], (list, tuple)):
        if any(not isinstance(row, (list, tuple)) for row in values):
            raise ValueError("ragged matrix")
        widths = {len(row) for row in values}
        if len(widths) != 1:
            raise ValueError("ragged matrix")
        return builtins_sum(builtins_sum(row) for row in values)
    return builtins_sum(values)


def comparison_text(a, operator, b):
    """Render a scalar comparison as Lean text, writing > and ≥ as < and ≤."""
    value = type(operator)
    if not isinstance(a, str) or not isinstance(b, str):
        raise TypeError("expected scalar predicate operands")
    if value in (ast.Gt, ast.GtE):
        a, b = b, a
    symbol = {
        ast.Gt: "<",
        ast.Lt: "<",
        ast.GtE: "≤",
        ast.LtE: "≤",
        ast.Eq: "=",
        ast.NotEq: "≠",
    }.get(value)
    if not symbol:
        raise ValueError("unsupported comparison")
    return f"{a} {symbol} {b}"
