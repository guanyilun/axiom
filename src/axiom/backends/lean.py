"""Render scalar and vector terms and their exact domains without assuming any proof goals."""

from fractions import Fraction

from .. import ops
from ..core import (
    BOOL,
    REAL,
    Binary,
    Constant,
    Expr,
    Let,
    Power,
    Require,
    Unary,
    Var,
    Vector,
    obligations,
)

IMPORTS = "import Mathlib.Basic.Real.Basic\n"
_SYMBOLS = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "eq": "=",
    "ne": "≠",
    "lt": "<",
    "le": "≤",
    "and": "∧",
    "or": "∨",
    "implies": "→",
}


_VECTOR = Vector("n")


def _sort(sort):
    if sort is REAL:
        return "ℝ"
    if sort is BOOL:
        return "Prop"
    if sort == _VECTOR:
        return "Fin n → ℝ"
    raise TypeError("unsupported Lean sort")


def _term(node: Expr, env: dict[Var, str], depth: int = 0) -> str:
    _sort(node.sort)

    def child(arg):
        return _term(arg, env, depth)

    match node:
        case Var():
            if node not in env:
                raise ValueError("unbound Lean variable")
            return env[node]
        case Constant():
            if node.sort is BOOL:
                return "True" if node.value else "False"
            q = Fraction(node.value)
            literal = f"({q.numerator} : ℝ)"
            return literal if q.denominator == 1 else f"({literal} / {q.denominator})"
        case Let():
            name = f"v{depth}"
            value = child(node.value)
            body = _term(node.body, {**env, node.var: name}, depth + 1)
            return f"(let {name} := {value}; {body})"
        case Require():
            # The condition belongs to the independently emitted domain.
            return child(node.value)
        case Power():
            return f"({child(node.base)} ^ {node.exponent})"
        case Unary(op="sum"):
            return f"(∑ i : Fin n, ({child(node.arg)}) i)"
        case Unary(op="neg") if node.sort == _VECTOR:
            return f"(fun i : Fin n => -(({child(node.arg)}) i))"
        case Unary(op="neg"):
            return f"(-{child(node.arg)})"
        case Unary(op="not"):
            return f"(¬ {child(node.arg)})"
        case Unary(op=op) if ops.get(op) is not None and node.sort is REAL:
            return f"({ops.get(op).lean} {child(node.arg)})"
        case Binary() if node.sort == _VECTOR:

            def at(arg):
                term = child(arg)
                return f"({term}) i" if arg.sort == _VECTOR else term

            return f"(fun i : Fin n => {at(node.left)} {_SYMBOLS[node.op]} {at(node.right)})"
        case Binary():
            return f"({child(node.left)} {_SYMBOLS[node.op]} {child(node.right)})"
        case _:
            raise TypeError(f"unsupported Lean expression: {type(node).__name__}")


def binders(parameters):
    """Use the same length and argument order in definitions and theorems."""
    symbolic = any(p.sort == _VECTOR for p in parameters)
    params = "(n : ℕ)" if symbolic else ""
    args = " n" if symbolic else ""
    for i, var in enumerate(parameters):
        params += f" (x{i} : {_sort(var.sort)})"
        args += f" x{i}"
    return params.strip(), args


def definitions(expr: Expr, parameters: tuple[Var, ...]) -> str:
    """Generate a pair of definitions for use inside a caller-owned Lean namespace."""
    if any(not isinstance(p, Var) or p.sort not in (REAL, _VECTOR) for p in parameters):
        raise TypeError("expected real scalar or vector parameters")
    env = {p: f"x{i}" for i, p in enumerate(parameters)}
    if len(env) != len(parameters):
        raise ValueError("parameters must have distinct identities")
    params, _ = binders(parameters)
    args = f" {params}" if params else ""
    domain = " ∧ ".join(_term(g, env) for g in obligations(expr)) or "True"
    value = _term(expr, env)
    sort = _sort(expr.sort)
    return (
        f"def defined{args} : Prop := {domain}\n"
        f"noncomputable def result{args} : {sort} := {value}\n"
    )


def imports_for(parameters):
    imports = IMPORTS
    if any(isinstance(p, Var) and p.sort == _VECTOR for p in parameters):
        imports += "import Mathlib.Data.Fintype.Basic\n"
        imports += "import Mathlib.Algebra.BigOperators.Group.Finset.Basic\n"
    return imports


def render(expr: Expr, parameters: tuple[Var, ...]) -> str:
    """Standalone Lean source. Only use result at inputs satisfying defined."""
    body = definitions(expr, parameters)
    extra = "".join(f"import {m}\n" for m in ops.imports_for(body))
    return imports_for(parameters) + extra + body
