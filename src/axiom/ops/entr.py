"""SciPy's entr: -x log(x) for x > 0 and 0 at x = 0.

AxiomFn.entr x = -x * Real.log x, which is 0 at 0 because Lean's Real.log is
total with log 0 = 0. SciPy gives -inf for x < 0; Axiom treats that as outside
the domain x >= 0.
"""

from fractions import Fraction

import sympy as sp

from ..core import Binary, Constant
from . import Elementwise, register


def _exact(x):
    return Fraction(0) if x == 0 else -sp.sympify(x) * sp.log(sp.sympify(x))


def _numpy(np, x):
    safe = np.where(x == 0, 1, x)
    return np.where(x == 0, 0, -x * np.log(safe))[()]


entr = register(
    Elementwise(
        name="entr",
        path="scipy.special.entr",
        lean="AxiomFn.entr",
        imports=("Mathlib.Analysis.SpecialFunctions.Log.Basic",),
        lemmas=("AxiomFn.entr_zero",),
        expansions=("AxiomFn.entr",),
        domain=lambda x: Binary("le", Constant(0), x),
        domain_text=lambda x: f"(0 : ℝ) ≤ {x}",
        exact=_exact,
        defined=lambda x: x >= 0,
        numpy=_numpy,
        jax="scipy.special.entr",
        valid=lambda jnp, x: x >= 0,
        library="entr.lean",
    )
)
