"""The real inverse tangent, total, with values strictly between -pi/2 and pi/2."""

import sympy as sp

from . import Elementwise, register

arctan = register(
    Elementwise(
        name="arctan",
        lean="Real.arctan",
        imports=("Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan",),
        # Real.tan_eq_sin_div_cos (in tan's lemmas) rewrites Real.tan (Real.arctan x)
        # before Real.tan_arctan can fire; the sin/cos division chain below then
        # closes the hijacked form, so both simp rewrite orders reach the answer.
        lemmas=(
            "Real.tan_arctan",
            "Real.arctan_neg",
            "Real.sin_arctan",
            "Real.cos_arctan",
            "div_div_eq_mul_div",
            "div_one",
            "div_mul_cancel₀",
            "Real.sqrt_ne_zero'",
            "add_pos_of_pos_of_nonneg",
            "zero_lt_one",
            "sq_nonneg",
        ),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.atan(sp.sympify(x)),
        defined=lambda x: True,
        numpy="arctan",
        jax="arctan",
    )
)
