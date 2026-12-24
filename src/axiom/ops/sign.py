"""The sign of a real: -1 below zero, 1 above, 0 at zero, defined everywhere."""

import sympy as sp

from . import Elementwise, register

sign = register(
    Elementwise(
        name="sign",
        lean="Real.sign",
        imports=("Mathlib.Basic.Real.Sign",),
        lemmas=("Real.sign_of_neg", "Real.sign_of_pos", "Real.sign_zero"),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.sign(sp.sympify(x)),
        defined=lambda x: True,
        numpy="sign",
        jax="sign",
        # Unfold the case definition and split on its conditions, then close
        # each sign case (abs x = ±x needs the order facts of the case).
        tactic=(
            "(simp only [Real.sign] <;> split_ifs"
            " <;> first | rfl | ring1 | linarith | nlinarith"
            " | (simp_all [abs_of_neg, abs_of_pos, abs_of_nonneg, abs_of_nonpos]"
            " <;> first | rfl | ring1 | linarith | nlinarith))"
        ),
    )
)
