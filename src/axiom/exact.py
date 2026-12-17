"""Exact evaluation and elementary injectivity certificates for axiom IR."""

from __future__ import annotations

from typing import Any

import sympy as sp
from sympy.matrices.matrixbase import MatrixBase

from .ir import ONE, DirectSum, Expr, Scalar, Space


def _dimension(space: Space, dimensions: dict[str, int]) -> int:
    if space == ONE:
        return 1
    if isinstance(space, DirectSum):
        return _dimension(space.left, dimensions) + _dimension(space.right, dimensions)
    name = space.name
    if name not in dimensions:
        raise ValueError(f"missing dimension for space {name!r}")
    n = dimensions[name]
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError(f"dimension for {name!r} must be a nonnegative integer")
    return n


def _matrix(value: Any, label: str) -> sp.Matrix:
    if not isinstance(value, MatrixBase):
        raise TypeError(f"{label} must be a SymPy matrix")
    if any(not x.is_Rational for x in value):
        raise TypeError(
            f"{label} must contain exact rational entries (no floats or symbols)"
        )
    return sp.Matrix(value)


def evaluate(
    expr: Expr | Scalar, bindings: dict[str, MatrixBase], dimensions: dict[str, int]
) -> sp.Matrix | sp.Rational:
    """Evaluate an operator expression over exact rational matrices."""
    if isinstance(expr, Scalar):
        return evaluate(expr.args[0], bindings, dimensions)[0, 0]
    if not isinstance(expr, Expr):
        raise TypeError("expr must be an axiom.ir Expr")
    m, n = _dimension(expr.codomain, dimensions), _dimension(expr.domain, dimensions)
    op = expr.op
    if op == "var":
        if expr.name not in bindings:
            raise ValueError(f"missing binding for operator {expr.name!r}")
        out = _matrix(bindings[expr.name], f"binding {expr.name!r}")
    elif op == "id":
        out = sp.eye(n)
    elif op == "zero":
        out = sp.zeros(m, n)
    elif op == "inv":
        a = evaluate(expr.args[0], bindings, dimensions)
        if a.rows != a.cols or a.det() == 0:
            raise ValueError(
                "inverse is undefined for a singular or nonsquare operator"
            )
        out = a.inv()
    elif op == "solve":
        a = evaluate(expr.args[0], bindings, dimensions)
        b = evaluate(expr.args[1], bindings, dimensions)
        if a.rows != a.cols or a.det() == 0:
            raise ValueError("solve is undefined for a singular or nonsquare operator")
        out = a.inv() * b
    elif op == "diagonal":
        out = sp.diag(*evaluate(expr.args[0], bindings, dimensions))
    elif op in ("scale_rows", "scale_cols"):
        a, b = (evaluate(x, bindings, dimensions) for x in expr.args)
        if op == "scale_rows":
            out = sp.Matrix(m, n, lambda i, j: a[i, 0] * b[i, j])
        else:
            out = sp.Matrix(m, n, lambda i, j: a[i, j] * b[j, 0])
    elif op == "columns":
        left, right = (evaluate(x, bindings, dimensions) for x in expr.args)
        out = left.row_join(right)
    elif op == "transpose":
        out = evaluate(expr.args[0], bindings, dimensions).T
    elif op in ("mul", "add", "sub"):
        a, b = (evaluate(x, bindings, dimensions) for x in expr.args)
        out = a * b if op == "mul" else (a + b if op == "add" else a - b)
    else:
        raise ValueError(f"unknown expression operation {op!r}")
    if out.shape != (m, n):
        raise ValueError(
            f"operator {expr.name or op!r} evaluated to shape {out.shape}, expected {(m, n)}"
        )
    return out


def certify_injectivity(matrix: MatrixBase) -> dict[str, Any]:
    """Return a checkable certificate: left inverse, or a nonzero null vector."""
    a = _matrix(matrix, "matrix")
    if a.rank() == a.cols:
        # Select independent rows; their square submatrix is invertible.
        rows = list(a.T.rref()[1])
        b = a[list(rows), :]
        left = b.inv() * sp.eye(a.rows)[rows, :]
        return {"kind": "left_inverse", "left_inverse": left}
    v = a.nullspace()[0]
    return {"kind": "nullvector", "vector": v}


def check_certificate(matrix: MatrixBase, cert: dict[str, Any]) -> bool:
    """Validate a certificate without relying on the certifier's rank decision."""
    a = _matrix(matrix, "matrix")
    try:
        if cert["kind"] == "left_inverse":
            left = _matrix(cert["left_inverse"], "left inverse")
            return left.shape == (a.cols, a.rows) and left * a == sp.eye(a.cols)
        if cert["kind"] == "nullvector":
            v = _matrix(cert["vector"], "null vector")
            return (
                v.shape == (a.cols, 1)
                and any(x != 0 for x in v)
                and a * v == sp.zeros(a.rows, 1)
            )
    except (KeyError, TypeError, ValueError):
        return False
    return False
