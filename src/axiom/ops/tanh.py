"""The real hyperbolic tangent, defined for every real."""

import sympy as sp

from . import Elementwise, register

tanh = register(
    Elementwise(
        name="tanh",
        lean="Real.tanh",
        imports=("Mathlib.Analysis.Complex.Trigonometric",),
        lemmas=("Real.tanh_neg", "Real.tanh_zero"),
        expansions=("Real.tanh_eq_sinh_div_cosh",),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.tanh(sp.sympify(x)),
        defined=lambda x: True,
        numpy="tanh",
        jax="tanh",
    )
)
