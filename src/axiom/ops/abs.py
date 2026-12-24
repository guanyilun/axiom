"""The absolute value, defined for every real."""

import sympy as sp

from . import Elementwise, register

abs = register(
    Elementwise(
        name="abs",
        lean="abs",
        imports=(),
        lemmas=("abs_mul", "abs_nonneg", "abs_mul_abs_self", "sq_abs", "abs_abs"),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.Abs(sp.sympify(x)),
        defined=lambda x: True,
        numpy="abs",
        jax="abs",
    )
)
