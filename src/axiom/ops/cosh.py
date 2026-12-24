"""The real hyperbolic cosine, defined for every real."""

import sympy as sp

from . import Elementwise, register

cosh = register(
    Elementwise(
        name="cosh",
        lean="Real.cosh",
        imports=("Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic",),
        lemmas=("Real.cosh_neg", "Real.cosh_zero", "Real.cosh_sq_sub_sinh_sq"),
        expansions=("Real.cosh_eq",),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.cosh(sp.sympify(x)),
        defined=lambda x: True,
        numpy="cosh",
        jax="cosh",
    )
)
