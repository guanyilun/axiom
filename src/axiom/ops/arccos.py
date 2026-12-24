"""The real inverse cosine, defined where the argument lies in [-1, 1].

NumPy gives nan outside -1 <= x <= 1, so that is the domain. Mathlib's
``Real.arccos`` is total (it extends by pi below -1 and by 0 above 1), and
``Real.cos_arccos`` recovers the argument on the domain.
"""

import sympy as sp

from ..core import Binary, Constant
from . import Elementwise, register

arccos = register(
    Elementwise(
        name="arccos",
        lean="Real.arccos",
        imports=("Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse",),
        lemmas=(
            "Real.cos_arccos",
            "Real.arccos_eq_pi_div_two_sub_arcsin",
            "Real.arccos_zero",
        ),
        domain=lambda x: Binary(
            "and", Binary("le", Constant(-1), x), Binary("le", x, Constant(1))
        ),
        domain_text=lambda x: f"(-1 : ℝ) ≤ {x} ∧ {x} ≤ 1",
        exact=lambda x: sp.acos(sp.sympify(x)),
        defined=lambda x: -1 <= x <= 1,
        numpy="arccos",
        jax="arccos",
        valid=lambda jnp, x: jnp.abs(x) <= 1,
        # Real.cos_arccos is conditional and simp does not discharge its
        # bounds from the guard (the arcsin finding), so rewrite and close the
        # bounds separately.  The arccos 0 identity needs arccos_zero before
        # the general pi / 2 - arcsin rewrite, which would also hit arccos 0.
        tactic=(
            "(first"
            " | ((rw [Real.cos_arccos] <;> "
            "(first | assumption | linarith | nlinarith | grind)))"
            " | ((rw [Real.arccos_zero, "
            "Real.arccos_eq_pi_div_two_sub_arcsin]) <;> done)"
            " | ((rw [Real.arccos_eq_pi_div_two_sub_arcsin]) <;> done))"
        ),
    )
)
