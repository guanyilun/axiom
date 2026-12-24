"""Floored remainder (NumPy mod), with the sign of the divisor."""

import sympy as sp

from ..core import REAL, Binary, Constant
from . import Elementwise, register


def _domain(x, y):
    return Binary("ne", y, Constant(0))


def _domain_text(x, y):
    return f"{y} ≠ 0"


mod = register(
    Elementwise(
        name="mod",
        lean="AxiomFn.mod",
        imports=(
            "Mathlib.Algebra.Order.Archimedean.Real.Basic",
            "Mathlib.Algebra.Order.Floor.Ring",
        ),
        lemmas=("AxiomFn.mod_periodic",),
        domain=_domain,
        domain_text=_domain_text,
        exact=lambda x, y: (
            sp.sympify(x) - sp.floor(sp.sympify(x) / sp.sympify(y)) * sp.sympify(y)
        ),
        defined=lambda x, y: sp.sympify(y) != 0,
        numpy="mod",
        jax="numpy.remainder",
        valid=lambda np, x, y: y != 0,
        params=(REAL, REAL),
        library="mod.lean",
        tactic="simp_all [AxiomFn.mod_periodic]",
    )
)
