"""The real sine, defined for every real."""

import sympy as sp

from . import Elementwise, register

sin = register(
    Elementwise(
        name="sin",
        lean="Real.sin",
        imports=("Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic",),
        lemmas=(
            "Real.sin_sq_add_cos_sq",
            "Real.cos_sq_add_sin_sq",
            "Real.sin_add",
            "Real.cos_add",
            "Real.sin_neg",
            "Real.cos_neg",
        ),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.sin(sp.sympify(x)),
        defined=lambda x: True,
        numpy="sin",
        jax="sin",
    )
)
