"""The real square root, defined for nonnegative arguments."""

import sympy as sp

from ..core import Binary, Constant
from . import Elementwise, register

sqrt = register(
    Elementwise(
        name="sqrt",
        lean="Real.sqrt",
        imports=("Mathlib.Analysis.SpecialFunctions.Sqrt",),
        lemmas=(
            "Real.sqrt_nonneg",
            "Real.sq_sqrt",
            "Real.sqrt_sq",
            "Real.mul_self_sqrt",
            # 0 ≤ ∑ i, x i * x i, for Real.mul_self_sqrt in norm's claims.
            "Finset.sum_nonneg",
            "mul_self_nonneg",
        ),
        domain=lambda x: Binary("le", Constant(0), x),
        domain_text=lambda x: f"(0 : ℝ) ≤ {x}",
        exact=lambda x: sp.sqrt(sp.sympify(x)),
        defined=lambda x: x >= 0,
        numpy="sqrt",
        jax="sqrt",
        valid=lambda jnp, x: x >= 0,
    )
)
