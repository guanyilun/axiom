"""Strict exact evaluation of real scalar and array expressions and predicates."""

import functools
import itertools
import operator
from collections.abc import Mapping
from fractions import Fraction

from .. import ops
from ..core import (
    BOOL,
    COMPLEX,
    NUMBERS,
    At,
    Below,
    Binary,
    Cond,
    Constant,
    Entrywise,
    Expr,
    Eye,
    Fourier,
    Full,
    Get,
    Length,
    Let,
    Loop,
    Mask,
    Matrix,
    Pointwise,
    Power,
    Product,
    Put,
    PutAt,
    Reduce,
    Require,
    Stack,
    Transpose,
    Tuple,
    Unary,
    Var,
    Vector,
    While,
    entry_of,
    mappable,
    shape_of,
    size_value,
)
from ..helpers import Call

_BINARY = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
    "eq": lambda a, b: _equal(a, b),
    "ne": lambda a, b: not _equal(a, b),
    "lt": operator.lt,
    "le": operator.le,
    "and": operator.and_,
    "or": operator.or_,
}


# Steps of a loop with a condition before exact evaluation gives up.
MOST_STEPS = 100_000


class DomainError(ValueError):
    """A required mathematical operation was undefined at the supplied point."""


Rational = Fraction | int


def _exact_number(value):
    """A rational, or an exact value of another call such as exp(1)."""
    if type(value) in (int, Fraction):
        return Fraction(value)
    import sympy as sp

    known = isinstance(value, sp.Expr) and value.is_number and value.is_real
    if known and not value.has(sp.Float):
        return value
    raise TypeError("expected an exact number")


def _equal(a, b) -> bool:
    """Whether two exact values are equal, also in different forms, such as
    (1 + sqrt(2)) ** 2 and 3 + 2 * sqrt(2)."""
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(map(_equal, a, b))
    if isinstance(a, _Complex) or isinstance(b, _Complex):
        a, b = _complex(a), _complex(b)
        return _equal(a.real, b.real) and _equal(a.imag, b.imag)
    if a == b:
        return True
    if all(isinstance(v, bool | int | Fraction) for v in (a, b)):
        return False
    import sympy as sp

    gap = sp.sympify(a) - sp.sympify(b)
    if gap.is_Rational:
        return bool(gap == 0)
    known = gap.equals(0)
    if known is None:
        raise TypeError(f"cannot decide whether {a} and {b} are equal")
    return bool(known)


class _Complex:
    """An exact complex number, as its two parts, so equal numbers compare equal."""

    __slots__ = ("imag", "real")
    is_Rational = False

    def __init__(self, real, imag=Fraction(0)):
        self.real, self.imag = real, imag

    def __eq__(self, other):
        return _equal(self, other)

    __hash__ = None

    def __add__(self, other):
        other = _complex(other)
        return _Complex(self.real + other.real, self.imag + other.imag)

    __radd__ = __add__

    def __neg__(self):
        return _Complex(-self.real, -self.imag)

    def __sub__(self, other):
        return self + -_complex(other)

    def __rsub__(self, other):
        return _complex(other) - self

    def __mul__(self, other):
        other = _complex(other)
        return _Complex(
            self.real * other.real - self.imag * other.imag,
            self.real * other.imag + self.imag * other.real,
        )

    __rmul__ = __mul__

    def conjugate(self):
        return _Complex(self.real, -self.imag)

    def __truediv__(self, other):
        size = other.real * other.real + other.imag * other.imag
        found = self * other.conjugate()
        return _Complex(found.real / size, found.imag / size)

    def __rtruediv__(self, other):
        return _complex(other) / self

    def __pow__(self, exponent):
        return functools.reduce(operator.mul, [self] * exponent, _Complex(Fraction(1)))


def _complex(value) -> _Complex:
    """An exact number of any kind as a complex one."""
    if isinstance(value, _Complex):
        return value
    if type(value) in (int, Fraction):
        return _Complex(Fraction(value))
    import sympy as sp

    if isinstance(value, sp.Expr) and value.is_number:
        return _Complex(*(_exact_part(part) for part in value.as_real_imag()))
    raise TypeError("expected an exact number")


def _exact_part(value):
    """The real or imaginary part of a finite exact number."""
    value = _exact_number(value)
    rational = getattr(value, "is_Rational", False)
    return Fraction(int(value.p), int(value.q)) if rational else value


def _fourier(x, kind, n):
    """The transform of one row, with cosines and sines as numbers of SymPy."""
    import sympy as sp

    inverse = kind in ("ifft", "irfft")
    if kind == "irfft":
        # The whole transform, whose other entries are conjugates. Entries that are
        # their own conjugates count with their real parts.
        x = [_complex(v) for v in x]
        x += [x[n - k].conjugate() for k in range(len(x), n)]
        x = [_Complex(v.real) if k in (0, n - k) else v for k, v in enumerate(x[:n])]
    # Angles that differ by whole turns have the same factor.
    turn = 2 * sp.pi * (1 if inverse else -1)
    angles = [turn * sp.Rational(k, n) for k in range(n)]
    factors = [_Complex(_exact_part(sp.cos(a)), _exact_part(sp.sin(a))) for a in angles]
    scale = Fraction(1, n) if inverse and n else Fraction(1)
    start = _Complex(Fraction(0))
    found = tuple(
        scale * sum((_complex(v) * factors[j * k % n] for j, v in enumerate(x)), start)
        for k in range(n // 2 + 1 if kind == "rfft" else n)
    )
    return tuple(z.real for z in found) if kind == "irfft" else found


def _shown(value):
    """Results with complex numbers of SymPy in place of those used here."""
    if isinstance(value, tuple):
        return tuple(map(_shown, value))
    if not isinstance(value, _Complex):
        return value
    import sympy as sp

    return sp.sympify(value.real) + sp.I * sp.sympify(value.imag)


_PARTS = {
    "complex": _complex,
    "conj": _Complex.conjugate,
    "real_part": lambda z: z.real,
    "imag_part": lambda z: z.imag,
}


def _map(op, *args):
    """Apply an operation at each entry of nested tuples and to scalars."""
    if not any(isinstance(a, tuple) for a in args):
        return op(*args)
    size = next(len(a) for a in args if isinstance(a, tuple))
    if any(isinstance(a, tuple) and len(a) != size for a in args):
        raise ValueError("array sizes differ")
    return tuple(
        _map(op, *(a[k] if isinstance(a, tuple) else a for a in args))
        for k in range(size)
    )


def _flat(value):
    if isinstance(value, tuple):
        return [entry for item in value for entry in _flat(item)]
    return [value]


def evaluate(
    expr: Expr, values: Mapping[Var, Rational | tuple]
) -> Fraction | tuple | bool:
    """Use exact inputs, a matrix as a tuple of rows, and enforce one value for
    each named size."""
    env = {}
    sizes = {}
    derived = []

    def bind(size, found):
        if isinstance(size, str) and not size.isidentifier():
            derived.append((size, found))
        elif sizes.setdefault(size, found) != found:
            raise ValueError("vector lengths differ")

    def size_of(size):
        found = size_value(size, sizes)
        if found is None:
            raise ValueError(f"no input determines the size {size}")
        return found

    for var, value in values.items():
        if not isinstance(var, Var):
            raise TypeError("expected input variables")
        entry = var.sort.entry if isinstance(var.sort, Stack) else entry_of(var.sort)
        number = _complex if entry is COMPLEX else _exact_number
        if var.sort in NUMBERS:
            env[var] = number(value)
        elif mappable(var.sort) and isinstance(value, tuple):
            parts = [value]
            for size in shape_of(var.sort):
                if not all(isinstance(part, tuple) for part in parts):
                    raise TypeError("expected scalar or tuple of exact rationals")
                for part in parts:
                    bind(size, len(part))
                parts = [entry for part in parts for entry in part]
            if any(isinstance(entry, tuple) for entry in parts):
                raise TypeError("expected scalar or tuple of exact rationals")
            env[var] = _map(number, value)
        else:
            raise TypeError("expected scalar or tuple of exact rationals")
    if any(size_of(size) != found for size, found in derived):
        raise ValueError("vector lengths differ")

    def visit(node, scope):
        if (
            node.sort not in (*NUMBERS, BOOL)
            and not mappable(node.sort)
            and not isinstance(node.sort, Product | Below | Mask)
        ):
            raise TypeError("unsupported exact sort")
        match node:
            case Constant():
                return _Complex(*node.value) if node.sort is COMPLEX else node.value
            case Unary(op="complex" | "conj" | "real_part" | "imag_part"):
                return _map(_PARTS[node.op], visit(node.arg, scope))
            case Var():
                if node not in scope:
                    raise ValueError(f"missing value for {node.name}")
                return scope[node]
            case Call():
                return visit(node.expanded(), scope)
            case Let():
                value = visit(node.value, scope)
                return visit(node.body, {**scope, node.var: value})
            case Cond():
                chosen = visit(node.condition, scope)
                return visit(node.then if chosen else node.orelse, scope)
            case Require():
                if not visit(node.condition, scope):
                    raise DomainError("unsatisfied requirement")
                return visit(node.value, scope)
            case Power():
                return _map(lambda b: b**node.exponent, visit(node.base, scope))
            case Length():
                visit(node.arg, scope)
                return Fraction(size_of(node.size))
            case Fourier():
                value = visit(node.arg, scope)
                if isinstance(node.sort, Matrix) and not value:
                    return value
                how = node.kind, size_of(node.size)
                if isinstance(node.sort, Matrix):
                    return tuple(_fourier(row, *how) for row in value)
                return _fourier(value, *how)
            case Transpose():
                return transpose(visit(node.arg, scope), node.arg.sort)
            case Binary(op="matmul"):
                return product(node, scope)
            case At():
                return visit(node.arg, scope)[visit(node.index, scope)]
            case Tuple():
                return tuple(visit(item, scope) for item in node.items)
            case Loop():
                return loop(node, scope)
            case While():
                return repeated(node, scope)
            case Unary(op="real"):
                return Fraction(visit(node.arg, scope))
            case Unary(op="sum"):
                return sum(_flat(visit(node.arg, scope)), Fraction(0))
            case Get():
                value = visit(node.arg, scope)
                return value[inside(node.index, value)]
            case Put():
                value, new = visit(node.arg, scope), visit(node.value, scope)
                return replaced(value, inside(node.index, value), new)
            case PutAt():
                value, k, new = (visit(c, scope) for c in node.children)
                return replaced(value, k, new)
            case Eye():
                rows = range(int(visit(node.length, scope)))
                return tuple(tuple(Fraction(i == j) for j in rows) for i in rows)
            case Full():
                entry = visit(node.value, scope)
                for size in reversed(shape_of(node.sort)):
                    entry = (entry,) * size_of(size)
                return entry
            case Reduce():
                return reduced(node, visit(node.arg, scope))
            case Unary(op="neg"):
                return _map(operator.neg, visit(node.arg, scope))
            case Unary(op="all" | "any"):
                test = all if node.op == "all" else any
                return test(_flat(visit(node.arg, scope)))
            case Unary(op="not"):
                return _map(operator.not_, visit(node.arg, scope))
            case Pointwise():
                args = [visit(a, scope) for a in node.args]
                try:
                    return ops.get(node.name).evaluate(*args)
                except ops.OutsideDomain as exc:
                    raise DomainError(str(exc)) from exc
            case Binary(op="implies"):
                # The conclusion may be undefined where the premise is false:
                # it is the condition of a branch that is not chosen.
                return not visit(node.left, scope) or visit(node.right, scope)
            case Binary() | Entrywise():
                a, b = visit(node.left, scope), visit(node.right, scope)
                if node.op == "div" and any(_equal(v, 0) for v in _flat(b)):
                    raise DomainError("division by zero")
                op = _BINARY[node.op]
                return op(a, b) if node.sort is BOOL else _map(op, a, b)
            case _:
                raise TypeError(f"unsupported exact expression: {type(node).__name__}")

    def replaced(array, k, new):
        if isinstance(array[k], tuple) and not isinstance(new, tuple):
            new = (new,) * len(array[k])
        return (*array[:k], new, *array[k + 1 :])

    def inside(k, value):
        if not -len(value) <= k < len(value):
            raise DomainError(f"index {k} is out of range for size {len(value)}")
        return k % len(value)

    def reduced(node, value):
        combine = {"sum": operator.add, "prod": operator.mul, "max": max, "min": min}
        combine = combine[node.op]
        start = {"sum": Fraction(0), "prod": Fraction(1)}.get(node.op)

        def line(entries):
            if start is None:
                return functools.reduce(combine, entries)
            if not node.running:
                return functools.reduce(combine, entries, start)
            found = itertools.accumulate(entries, combine, initial=start)
            return tuple(found)[1:]

        sizes = shape_of(node.arg.sort)
        if start is None and 0 in (size_of(sizes[k]) for k in node.reduced):
            # Also where the result has no entries, as in NumPy and JAX.
            raise DomainError(f"{node.op} of no entries")
        if node.axis is None or isinstance(node.arg.sort, Vector):
            return line(_flat(value))
        if node.axis == 1:
            return tuple(map(line, value))
        lines = tuple(map(line, transpose(value, node.arg.sort)))
        if not node.running:
            return lines
        rows = range(len(value))
        return tuple(tuple(column[i] for column in lines) for i in rows)

    def transpose(value, sort):
        if not isinstance(sort, Matrix):
            return value
        return tuple(tuple(row[j] for row in value) for j in range(size_of(sort.cols)))

    def product(node, scope):
        a, b = visit(node.left, scope), visit(node.right, scope)

        def dot(x, y):
            return sum((p * q for p, q in zip(x, y, strict=True)), Fraction(0))

        if isinstance(node.right.sort, Matrix):
            columns = transpose(b, node.right.sort)
            if isinstance(node.left.sort, Matrix):
                return tuple(tuple(dot(row, c) for c in columns) for row in a)
            return tuple(dot(a, c) for c in columns)
        if isinstance(node.left.sort, Matrix):
            return tuple(dot(row, b) for row in a)
        return dot(a, b)

    def repeated(node, scope):
        states = tuple(visit(e, scope) for e in node.init)
        for _ in range(MOST_STEPS):
            inner = {**scope, **dict(zip(node.states, states, strict=True))}
            if node.kind == "always" and not visit(node.output, inner):
                return False
            if not visit(node.condition, inner):
                return node.kind == "always" or visit(node.output, inner)
            result = visit(node.step, inner)
            states = (result,) if len(node.states) == 1 else result
        # Whether it would stop later is unknown, so this is not a DomainError.
        raise RuntimeError(f"a loop is still running after {MOST_STEPS} steps")

    def loop(node, scope):
        stop = int(visit(node.stop, scope))
        states = tuple(visit(e, scope) for e in node.init)
        found = []
        for k in range(stop):
            inner = {**scope, node.index: k}
            inner.update(zip(node.states, states, strict=True))
            if node.each:
                found.append(visit(node.output, inner))
            result = visit(node.step, inner)
            states = (result,) if len(node.states) == 1 else result
        if node.each:
            return all(found) if node.sort is BOOL else tuple(found)
        final = dict(zip(node.states, states, strict=True))
        return visit(node.output, {**scope, **final})

    return _shown(visit(expr, env))
