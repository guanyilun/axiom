"""Real powers of a positive base, defined for x > 0."""

import sympy as sp

from ..core import REAL, Binary, Constant
from . import Elementwise, register

power = register(
    Elementwise(
        name="power",
        lean="Real.rpow",
        imports=("Mathlib.Analysis.SpecialFunctions.Pow.Real",),
        lemmas=(
            "Real.rpow_add",
            "Real.rpow_add_one",
            "Real.rpow_one",
            "Real.rpow_two",
            "Real.log_rpow",
        ),
        domain=lambda x, y: Binary("lt", Constant(0), x),
        domain_text=lambda x, y: f"(0 : ℝ) < {x}",
        exact=lambda x, y: sp.sympify(x) ** sp.sympify(y),
        defined=lambda x, y: x > 0,
        numpy="power",
        jax="power",
        valid=lambda jnp, x, y: x > 0,
        params=(REAL, REAL),
        # Goals use the x ^ y notation, which Mathlib's facts about Real.rpow
        # are stated in; the real exponent's annotation marks the function.
        render=lambda x, y: f"({x} ^ ({y} : ℝ))",
        mark=" ^ (",
        # The rewrite fact for log (x ^ y) is conditional (0 < x), which the
        # generated simp alternatives do not discharge: rewrite explicitly and
        # close the side condition from the guard (arcsin's F0188 pattern).
        tactic=(
            "(rw [Real.log_rpow]"
            " <;> first | rfl | ring1 | assumption | linarith | nlinarith | grind)"
        ),
    )
)
