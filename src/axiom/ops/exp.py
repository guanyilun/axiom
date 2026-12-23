"""The real exponential, defined for every real."""

import sympy as sp

from . import Elementwise, register

exp = register(
    Elementwise(
        name="exp",
        lean="Real.exp",
        imports=("Mathlib.Analysis.SpecialFunctions.Exp",),
        lemmas=(
            "Real.exp_add",
            "Real.exp_sub",
            "Real.exp_zero",
            "Real.exp_pos",
            # For sigmoid's claims: exp at opposite arguments, exp(-c) vs exp c.
            "Real.exp_neg",
        ),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.exp(sp.sympify(x)),
        defined=lambda x: True,
        numpy="exp",
        jax="exp",
    )
)
