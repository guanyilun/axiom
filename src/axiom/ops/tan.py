"""The real tangent, defined where the cosine does not vanish."""

import sympy as sp

from ..core import Binary, Constant, Pointwise
from . import Elementwise, register

tan = register(
    Elementwise(
        name="tan",
        lean="Real.tan",
        imports=("Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic",),
        lemmas=(
            "Real.tan_eq_sin_div_cos",
            "Real.tan_neg",
            "Real.cos_neg",
            "Real.sin_neg",
        ),
        domain=lambda x: Binary("ne", Pointwise("cos", (x,)), Constant(0)),
        domain_text=lambda x: f"Real.cos {x} ≠ 0",
        exact=lambda x: sp.tan(sp.sympify(x)),
        defined=lambda x: sp.cos(sp.sympify(x)) != 0,
        numpy="tan",
        jax="tan",
        valid=lambda jnp, x: jnp.cos(x) != 0,
    )
)
