"""Truncated remainder (NumPy fmod), with the sign of the dividend."""

import sympy as sp

from ..core import REAL, Binary, Constant
from . import Elementwise, register


def _domain(x, y):
    return Binary("ne", y, Constant(0))


def _domain_text(x, y):
    return f"{y} ≠ 0"


fmod = register(
    Elementwise(
        name="fmod",
        lean="AxiomFn.fmod",
        imports=(
            "Mathlib.Algebra.Order.Archimedean.Real.Basic",
            "Mathlib.Algebra.Order.Floor.Ring",
        ),
        lemmas=(),
        domain=_domain,
        domain_text=_domain_text,
        exact=lambda x, y: (
            sp.sympify(x)
            - sp.sign(sp.sympify(x) / sp.sympify(y))
            * sp.floor(sp.Abs(sp.sympify(x) / sp.sympify(y)))
            * sp.sympify(y)
        ),
        defined=lambda x, y: sp.sympify(y) != 0,
        numpy="fmod",
        jax="numpy.fmod",
        valid=lambda np, x, y: y != 0,
        params=(REAL, REAL),
        library="fmod.lean",
        expansions=("AxiomFn.fmod",),
    )
)
