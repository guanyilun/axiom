"""Render scalar and vector terms and their exact domains without assuming any proof goals."""

from fractions import Fraction

from .. import ops
from ..core import (
    BOOL,
    REAL,
    Binary,
    Constant,
    Expr,
    Length,
    Let,
    Pointwise,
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
        case Length() if node.arg.sort == _VECTOR:
            return "(n : ℝ)"
        case Length():
            return f"({node.arg.sort.length} : ℝ)"
        case Unary(op="sum"):
            return f"(∑ i : Fin n, ({child(node.arg)}) i)"
        case Unary(op="neg") if node.sort == _VECTOR:
            return f"(fun i : Fin n => -(({child(node.arg)}) i))"
        case Unary(op="neg"):
            return f"(-{child(node.arg)})"
        case Unary(op="not"):
            return f"(¬ {child(node.arg)})"
        case Pointwise() if node.sort is REAL:
            return ops.get(node.name).lean_text(*map(child, node.args))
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


# Expand each summand into monomials, split the sums, pull constant factors
# out and count constant terms. What remains is polynomial in a few sums and
# n, so field_simp can clear denominators such as a mean's length n.
SUM_ALGEBRA = (
    "((try simp only [Pi.pow_apply] at *) <;> (try ring_nf at *)"
    " <;> (try simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib,"
    " Finset.sum_neg_distrib, ← Finset.mul_sum, ← Finset.sum_mul, Finset.sum_const,"
    " Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, smul_eq_mul] at *)"
    " <;> (try field_simp) <;> ring1)"
)


# Definedness: unfold lets, write a * a as a square, split conjunctions, then
# use positivity (sums of squares, lengths) or the guard (n ≠ 0 from 0 < n).
DOMAIN = (
    "((try simp (config := { zeta := true }) only [Pi.pow_apply, ← sq] at *)"
    " <;> (try intro) <;> (repeat' apply And.intro)"
    " <;> first | assumption | positivity | (intro hz; linarith)"
    " | (simp_all <;> grind) | grind)"
)


def imports_for(parameters):
    imports = IMPORTS
    if any(isinstance(p, Var) and p.sort == _VECTOR for p in parameters):
        imports += "import Mathlib.Data.Fintype.Basic\n"
        imports += "import Mathlib.Data.Fintype.Card\n"
        imports += "import Mathlib.Algebra.BigOperators.Group.Finset.Basic\n"
        imports += "import Mathlib.Algebra.BigOperators.Ring.Finset\n"
        imports += "import Mathlib.Tactic.FieldSimp\n"
        imports += "import Mathlib.Tactic.Positivity.Finset\n"
        imports += "import Mathlib.Tactic.Linarith\n"
    return imports


def with_function_imports(source: str) -> str:
    """Add the modules of registered functions the source uses after its imports."""
    extra = "".join(f"import {m}\n" for m in ops.imports_for(source))
    if not extra:
        return source
    lines = source.splitlines(keepends=True)
    last = max(i for i, line in enumerate(lines) if line.startswith("import "))
    return "".join(lines[: last + 1]) + extra + "".join(lines[last + 1 :])


def render(expr: Expr, parameters: tuple[Var, ...]) -> str:
    """Standalone Lean source. Only use result at inputs satisfying defined."""
    body = definitions(expr, parameters)
    extra = "".join(f"import {m}\n" for m in ops.imports_for(body))
    return imports_for(parameters) + extra + body
