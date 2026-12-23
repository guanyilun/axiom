"""The real inverse sine, defined where the argument lies in [-1, 1].

NumPy gives nan outside -1 <= x <= 1, so that is the domain. Mathlib's
``Real.arcsin`` is total (it extends by +-pi / 2), and ``Real.sin_arcsin``
recovers the argument on the domain.
"""

import sympy as sp

from ..core import Binary, Constant
from . import Elementwise, register

arcsin = register(
    Elementwise(
        name="arcsin",
        lean="Real.arcsin",
        imports=("Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse",),
        lemmas=("Real.sin_arcsin", "Real.arcsin_neg"),
        domain=lambda x: Binary(
            "and", Binary("le", Constant(-1), x), Binary("le", x, Constant(1))
        ),
        domain_text=lambda x: f"(-1 : ℝ) ≤ {x} ∧ {x} ≤ 1",
        exact=lambda x: sp.asin(sp.sympify(x)),
        defined=lambda x: -1 <= x <= 1,
        numpy="arcsin",
        jax="arcsin",
        valid=lambda jnp, x: jnp.abs(x) <= 1,
        # Real.sin_arcsin is conditional; simp does not discharge its bounds
        # from the guard, so rewrite with it and close the bounds separately.
        tactic=(
            "((rw [Real.sin_arcsin] <;> "
            "(first | assumption | linarith | nlinarith | grind)))"
        ),
    )
)
