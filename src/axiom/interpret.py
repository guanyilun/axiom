"""Evaluate source programs over Lean terms, exact numbers, arrays or operators.

One interpreter serves the first lowering of a function, which evaluates each
node as it is built, and every later evaluation of the cached program. A
verifier supplies ``call`` to resolve calls to other functions.
"""

import ast
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from numbers import Number

from . import array_ops, ops
from .core import (
    BOOL,
    REAL,
    Apply,
    Binary,
    Constant,
    Expr,
    Index,
    Length,
    Let,
    Matrix,
    Pointwise,
    Power,
    Product,
    Rearrange,
    Transpose,
    Tuple,
    Unary,
    Vector,
)
from .series import Series, pointwise
from .shapes import flatten, nested

ARITHMETIC = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.MatMult: "matmul",
}
RELATIONS = {
    ast.Eq: "eq",
    ast.NotEq: "ne",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
}
_AST = {name: op for op, name in (*ARITHMETIC.items(), *RELATIONS.items())}


class Conjunction(str):
    """Lean text of a conjunction that keeps its parts, so each can be a hypothesis."""

    parts: tuple[str, ...]

    def __new__(cls, *conditions):
        parts = tuple(p for c in conditions for p in getattr(c, "parts", (c,)))
        text = super().__new__(cls, " ∧ ".join(f"({p})" for p in parts))
        text.parts = parts
        return text


def conditions(value) -> tuple:
    """The parts of a lowered condition: several for a conjunction, else one."""
    return getattr(value, "parts", (value,))


@dataclass
class Context:
    """``arithmetic=None`` selects formal Lean terms; otherwise values are concrete."""

    call: Callable
    arithmetic: Callable | None = None
    reduction: Callable | None = None
    literal: Callable = Fraction
    obligations: list | None = None
    expansions: dict | None = None


def head(node: Expr) -> tuple[type, dict]:
    """The node's class and the parameters that are not operands."""
    match node:
        case Constant():
            return Constant, {"value": node.value}
        case Binary() | Unary():
            return type(node), {"op": node.op}
        case Power():
            return Power, {"exponent": node.exponent}
        case Index():
            return Index, {"index": node.index}
        case Rearrange():
            return Rearrange, {"entries": node.entries, "shape": node.shape}
        case Apply():
            return Apply, {"function": node.function}
        case Pointwise():
            return Pointwise, {"name": node.name}
        case Length() | Transpose() | Tuple():
            return type(node), {}
    raise TypeError(f"cannot interpret {type(node).__name__}")


def step(kind: type, params: dict, args: tuple, ctx: Context):
    """Evaluate one node from its operands' values."""
    if kind is Apply:
        return ctx.call(params["function"], args)
    if kind is Tuple:
        return tuple(args)
    if kind is Rearrange:
        return _rearrange(params["entries"], params["shape"], args)
    if ctx.arithmetic is None:
        return _formal(kind, params, args, ctx.obligations, ctx.expansions)
    if kind is Constant:
        return ctx.literal(params["value"])
    if kind is Index:
        return args[0][params["index"]]
    if kind is Length:
        return ctx.literal(len(args[0]))
    if kind is Transpose:
        if not hasattr(args[0], "T"):
            raise TypeError("transpose expects an array or operator")
        return args[0].T
    if kind is Unary and params["op"] == "sum":
        if ctx.reduction:
            return ctx.reduction(args[0])
        return Fraction(array_ops.sum(args[0]))
    if kind is Unary and params["op"] == "neg":
        return -args[0]
    if kind is Pointwise:
        evaluate = ops.get(params["name"]).evaluate
        if any(hasattr(a, "reshape") for a in args):
            import numpy as np

            return np.frompyfunc(evaluate, len(args), 1)(*args)
        return evaluate(*args)
    if kind is Power:
        return ctx.arithmetic(ast.Pow(), args[0], params["exponent"])
    if kind is Binary and params["op"] == "and":
        return bool(args[0]) and bool(args[1])
    return ctx.arithmetic(_AST[params["op"]](), *args)


def _rearrange(entries, shape, args):
    """Move entries. Values are Lean terms in nested tuples, or NumPy arrays."""
    if any(isinstance(a, Series) for a in args):
        raise TypeError("expected arrays of fixed size")
    arrays = [a for a in args if not isinstance(a, tuple) and hasattr(a, "reshape")]
    flat = [tuple(a.reshape(-1)) if hasattr(a, "reshape") else flatten(a) for a in args]
    moved = tuple(flat[k][i] for k, i in entries)
    if arrays or not any(isinstance(a, str | tuple) for a in args):
        import numpy as np

        return np.array(moved, dtype=object).reshape(shape)
    return nested(moved, shape)


def _formal(kind, params, args, obligations, expansions):
    if kind is Constant:
        v = Fraction(params["value"])
        return (
            f"(({v.numerator} : ℝ) / {v.denominator})"
            if v.denominator != 1
            else f"({v.numerator} : ℝ)"
        )
    if kind is Pointwise:
        return _function_text(ops.get(params["name"]), args, obligations)
    a = args[0]
    if kind is Length:
        if isinstance(a, Series):
            return "(n : ℝ)"
        if not isinstance(a, tuple):
            raise TypeError("length expects a vector")
        return f"({len(a)} : ℝ)"
    if kind is Index:
        index = params["index"]
        for i in index if isinstance(index, tuple) else (index,):
            if not isinstance(a, tuple) or i >= len(a):
                raise ValueError("expected an in-bounds, nonnegative literal index")
            a = a[i]
        return a
    if kind is Transpose:
        if not isinstance(a, tuple):
            raise TypeError("transpose expects an array")
        return tuple(zip(*a, strict=True)) if isinstance(a[0], tuple) else a
    if kind is Unary and params["op"] == "sum":
        if isinstance(a, Series):
            return a.total(expansions)
        if not isinstance(a, tuple):
            raise TypeError("sum expects an array")
        return array_ops.reduce_sum(a)
    if kind is Unary and params["op"] != "neg":
        raise TypeError(f"unsupported operation {params['op']}")
    if kind is Unary:
        return (
            pointwise(ast.Sub(), "(0 : ℝ)", a, None)
            if isinstance(a, Series)
            else array_ops.negate(a)
        )
    if kind is Binary and params["op"] in RELATIONS.values():
        return array_ops.comparison_text(a, _AST[params["op"]](), args[1])
    if kind is Binary and params["op"] == "and":
        return Conjunction(a, args[1])
    power = kind is Power
    exponent = params["exponent"] if power else None
    operator = ast.Pow() if power else _AST[params["op"]]()
    b = f"({exponent} : ℝ)" if power else args[1]
    if isinstance(a, Series) or isinstance(b, Series):
        if isinstance(operator, ast.MatMult):
            if not isinstance(a, Series) or not isinstance(b, Series):
                raise TypeError("inner product needs two symbolic vectors")
            return pointwise(ast.Mult(), a, b, None).total(expansions)
        return pointwise(operator, a, b, exponent)
    return array_ops.binary(operator, a, b, exponent, obligations)


def _function_text(function, args, obligations):
    """Apply a function entrywise as Lean text, recording its domain conditions."""
    arrays = [a for a in args if isinstance(a, tuple)]
    if arrays:
        return tuple(
            _function_text(
                function,
                [a[k] if isinstance(a, tuple) else a for a in args],
                obligations,
            )
            for k in range(len(arrays[0]))
        )
    if any(isinstance(a, Series) for a in args):
        # Entry i of a vector of length n. Only total functions apply (the core
        # rejects others); the result is a new vector, opaque to expansions.
        if function.domain_text(*(["t"] * len(args))) is not None:
            raise TypeError(
                f"{function.name} of a vector of length n needs a total function"
            )
        entries = [a.expression if isinstance(a, Series) else a for a in args]
        return Series.variable(f"(fun i => {function.lean_text(*entries)})")
    if not all(isinstance(a, str) for a in args):
        raise TypeError(f"{function.name} of symbolic vectors is unsupported")
    condition = function.domain_text(*args)
    if condition is not None and obligations is not None:
        obligations.append(condition)
    return function.lean_text(*args)


def evaluate(program, values, ctx: Context):
    """Evaluate a lowered program. Statements run in order, each node once."""
    if len(values) != len(program.inputs):
        raise TypeError("wrong number of arguments")
    # The program keeps every node alive, so identities are unique here.
    results = dict(zip(map(id, program.inputs), values, strict=True))

    def visit(node):
        key = id(node)
        if key not in results:
            args = tuple(visit(c) for c in node.children)
            results[key] = step(*head(node), args, ctx)
        return results[key]

    body = program.body
    while isinstance(body, Let):
        visit(body.value)
        body = body.body
    return visit(body)


def value_sort(value):
    """The sort of a value produced by any interpretation."""
    if isinstance(value, Expr):
        return value.sort
    if isinstance(value, Series):
        return Vector("n")
    if isinstance(value, bool):
        return BOOL
    if isinstance(value, complex) or getattr(value, "dtype", None) in (
        "complex64",
        "complex128",
    ):
        raise TypeError("arrays of fixed size are real")
    if getattr(value, "is_number", False) and value.is_real is False:
        raise TypeError("expected a real number")
    if isinstance(value, str | Number) or hasattr(value, "as_numer_denom"):
        return REAL
    if isinstance(value, tuple) and value:
        items = tuple(map(value_sort, value))
        if all(s is REAL for s in items):
            return Vector(len(value))
        rows = items[0]
        if isinstance(rows, Vector) and rows.length != "n" and set(items) == {rows}:
            # Symmetry is declared by a specification, never inferred.
            return Matrix(len(value), rows.length)
        return Product(items)
    shape = getattr(value, "shape", None)
    if isinstance(shape, tuple) and len(shape) <= 2 and all(shape):
        # NumPy and JAX arrays.
        return (
            REAL if not shape else Vector(*shape) if len(shape) == 1 else Matrix(*shape)
        )
    raise TypeError(f"cannot assign a sort to {type(value).__name__}")
