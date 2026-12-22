"""The natural logarithm, defined for positive arguments."""

import sympy as sp

from ..core import Binary, Constant
from . import Elementwise, register

log = register(
    Elementwise(
        name="log",
        lean="Real.log",
        imports=("Mathlib.Analysis.SpecialFunctions.Log.Basic",),
        lemmas=(
            "Real.log_mul",
            "Real.log_div",
            "Real.log_one",
            "Real.log_exp",
            "Real.exp_log",
        ),
        domain=lambda x: Binary("lt", Constant(0), x),
        domain_text=lambda x: f"(0 : ℝ) < {x}",
        exact=lambda x: sp.log(sp.sympify(x)),
        defined=lambda x: x > 0,
        numpy="log",
        jax="log",
        valid=lambda jnp, x: x > 0,
    )
)
