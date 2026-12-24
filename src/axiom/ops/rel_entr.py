"""SciPy's rel_entr: x log(x / y) for x, y > 0, 0 at x = 0 with y >= 0.

AxiomFn.rel_entr x y = x * Real.log x - x * Real.log y, equal to x log(x / y)
for x, y > 0 and 0 at x = 0 (Lean's Real.log 0 = 0). SciPy gives inf
elsewhere; that is outside Axiom's domain.
"""

from fractions import Fraction

import sympy as sp

from ..core import REAL, Binary, Constant
from . import Elementwise, register


def _exact(x, y):
    if x == 0:
        return Fraction(0)
    return sp.sympify(x) * sp.log(sp.sympify(x) / sp.sympify(y))


def _numpy(np, x, y):
    zero = x == 0
    safe_x, safe_y = np.where(zero, 1, x), np.where(zero, 1, y)
    return np.where(zero, 0, safe_x * np.log(safe_x / safe_y))[()]


rel_entr = register(
    Elementwise(
        name="rel_entr",
        path="scipy.special.rel_entr",
        lean="AxiomFn.rel_entr",
        imports=("Mathlib.Analysis.SpecialFunctions.Log.Basic",),
        lemmas=("AxiomFn.rel_entr_self", "AxiomFn.rel_entr_zero_left"),
        expansions=("AxiomFn.rel_entr",),
        domain=lambda x, y: Binary(
            "or",
            Binary("and", Binary("eq", x, Constant(0)), Binary("le", Constant(0), y)),
            Binary("and", Binary("lt", Constant(0), x), Binary("lt", Constant(0), y)),
        ),
        domain_text=lambda x, y: (
            f"({x} = 0 ∧ (0 : ℝ) ≤ {y}) ∨ ((0 : ℝ) < {x} ∧ (0 : ℝ) < {y})"
        ),
        exact=_exact,
        defined=lambda x, y: (x == 0 and y >= 0) or (x > 0 and y > 0),
        numpy=_numpy,
        jax="scipy.special.rel_entr",
        valid=lambda jnp, x, y: ((x == 0) & (y >= 0)) | ((x > 0) & (y > 0)),
        params=(REAL, REAL),
        library="rel_entr.lean",
    )
)
