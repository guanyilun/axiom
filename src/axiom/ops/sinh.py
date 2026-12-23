"""The real hyperbolic sine, defined for every real."""

import sympy as sp

from . import Elementwise, register

sinh = register(
    Elementwise(
        name="sinh",
        lean="Real.sinh",
        imports=("Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic",),
        lemmas=(
            "Real.sinh_eq",
            "Real.sinh_neg",
            "Real.sinh_zero",
        ),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.sinh(sp.sympify(x)),
        defined=lambda x: True,
        numpy="sinh",
        jax="sinh",
    )
)
