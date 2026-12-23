"""The real inverse hyperbolic tangent, defined strictly between -1 and 1."""

import sympy as sp

from ..core import Binary, Constant
from . import Elementwise, register

arctanh = register(
    Elementwise(
        name="arctanh",
        lean="Real.artanh",
        imports=(
            "Mathlib.Analysis.SpecialFunctions.Artanh",
            "Mathlib.Tactic.Linarith",
        ),
        lemmas=("Real.tanh_artanh", "Real.artanh_eq_half_log"),
        domain=lambda x: Binary(
            "and",
            Binary("lt", Constant(-1), x),
            Binary("lt", x, Constant(1)),
        ),
        domain_text=lambda x: f"(-1 : ℝ) < {x} ∧ {x} < 1",
        exact=lambda x: sp.log((1 + sp.sympify(x)) / (1 - sp.sympify(x))) / 2,
        defined=lambda x: bool(x > -1) and bool(x < 1),
        numpy="arctanh",
        jax="arctanh",
        valid=lambda jnp, x: (x > -1) & (x < 1),
        # Both inverse facts are conditional on -1 < x < 1, which simp does not
        # discharge: rewrite with them and close the side goals from the guard.
        tactic=(
            "(first"
            " | (rw [Real.tanh_artanh] <;> (first | rfl | assumption | linarith"
            " | nlinarith | grind))"
            " | (rw [Real.artanh_eq_half_log] <;> (first | rfl | ring1 | assumption"
            " | linarith | nlinarith | grind)))"
        ),
    )
)
