"""Deterministic exhaustive grids for axiom contract inputs."""

from __future__ import annotations

from itertools import islice, product

import sympy as sp

from ..contracts import Int
from ..core import Operator
from ..exact import _dimension, _matrix


def _is_var(x):
    return (isinstance(x, Operator) and x.op == "var") or (
        isinstance(x, Int) and not x.args
    )


def _as_int(value):
    if type(value) is int:
        return value
    if isinstance(value, sp.Rational) and value.is_Integer:
        return int(value)
    raise ValueError("integer inputs require integer grid values")


def cases(inputs, dimensions, *, fixed=None, values=(-1, 0, 1), limit=256):
    """Visit up to limit grid points in deterministic row-major order."""
    if type(limit) is not int or limit <= 0:
        raise ValueError("limit must be a strictly positive integer")
    if not isinstance(dimensions, dict):
        raise TypeError("dimensions must be a dict")
    for name, n in dimensions.items():
        if not isinstance(name, str) or not name:
            raise TypeError("dimension names must be non-empty strings")
        if type(n) is not int or n < 0:
            raise ValueError("dimensions must be nonnegative plain integers")

    try:
        inputs = tuple(inputs)
    except TypeError:
        raise TypeError("inputs must be an iterable of variables") from None
    if fixed is None:
        fixed = {}
    if not isinstance(fixed, dict):
        raise TypeError("fixed must be a dict or None")
    values = tuple(values)
    for value in values:
        if type(value) is not int and not isinstance(value, sp.Rational):
            raise TypeError("grid values must be exact integers or rationals")

    by_name = {}
    for x in inputs:
        if not _is_var(x) or not isinstance(x.name, str) or not x.name:
            raise TypeError("inputs must be named Expr or Int variables")
        if x.name in by_name:
            raise ValueError(f"duplicate input name {x.name!r}")
        by_name[x.name] = x
    if set(fixed) - set(by_name):
        raise ValueError("fixed contains a name that is not an input")

    base, free, count = {}, [], 0
    for x in inputs:
        name = x.name
        if name in fixed:
            value = fixed[name]
            if isinstance(x, Int):
                if type(value) is not int:
                    raise TypeError(f"fixed {name!r} must be a Python int")
                base[name] = value
            else:
                matrix = _matrix(value, f"fixed {name!r}")
                rows = _dimension(x.codomain, dimensions)
                cols = _dimension(x.domain, dimensions)
                if matrix.shape != (rows, cols):
                    raise ValueError(f"fixed {name!r} has the wrong shape")
                base[name] = matrix
        elif isinstance(x, Int):
            free.append((name, None, 0, 1))
            count += 1
        else:
            rows = _dimension(x.codomain, dimensions)
            cols = _dimension(x.domain, dimensions)
            free.append((name, rows, cols, rows * cols))
            count += rows * cols

    if any(rows is None for _, rows, _, _ in free):
        for value in values:
            _as_int(value)
    for point in islice(product(values, repeat=count), limit):
        env = dict(base)
        at = 0
        for name, rows, cols, size in free:
            chunk = point[at : at + size]
            at += size
            if rows is None:
                env[name] = _as_int(chunk[0])
            elif size:
                env[name] = sp.Matrix(rows, cols, chunk)
            else:
                env[name] = sp.zeros(rows, cols)
        yield env
