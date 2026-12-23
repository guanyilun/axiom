"""SciPy's xlogy: x log(y), and 0 where x = 0 whatever y is.

Lean's Real.log is total, so AxiomFn.xlogy x y = x * Real.log y is already 0
at x = 0; the domain x = 0 or y > 0 is SciPy's.
"""

from fractions import Fraction

import sympy as sp

from ..core import REAL, Binary, Constant
from . import Elementwise, register


def _exact(x, y):
    return Fraction(0) if x == 0 else sp.sympify(x) * sp.log(sp.sympify(y))


def _numpy(np, x, y):
    # log(y) is not evaluated where x = 0 (y may be 0 or negative there).
    safe = np.where(x == 0, 1, y)
    return np.where(x == 0, 0, x * np.log(safe))[()]


xlogy = register(
    Elementwise(
        name="xlogy",
        path="scipy.special.xlogy",
        lean="AxiomFn.xlogy",
        imports=("Mathlib.Analysis.SpecialFunctions.Log.Basic",),
        lemmas=("AxiomFn.xlogy_zero_left",),
        expansions=("AxiomFn.xlogy",),
        domain=lambda x, y: Binary(
            "or", Binary("eq", x, Constant(0)), Binary("lt", Constant(0), y)
        ),
        domain_text=lambda x, y: f"{x} = 0 ∨ (0 : ℝ) < {y}",
        exact=_exact,
        defined=lambda x, y: x == 0 or y > 0,
        numpy=_numpy,
        jax="scipy.special.xlogy",
        valid=lambda jnp, x, y: (x == 0) | (y > 0),
        params=(REAL, REAL),
        library="xlogy.lean",
    )
)
