"""The real cosine, defined for every real."""

import sympy as sp

from . import Elementwise, register

cos = register(
    Elementwise(
        name="cos",
        lean="Real.cos",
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
        exact=lambda x: sp.cos(sp.sympify(x)),
        defined=lambda x: True,
        numpy="cos",
        jax="cos",
    )
)
