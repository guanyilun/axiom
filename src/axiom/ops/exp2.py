"""exp2: 2 ** x, total.

Axiom defines AxiomFn.exp2 x = exp (x log 2) in ops/lean/exp2.lean with its
facts (2 ** (x + y) = 2 ** x * 2 ** y, log (2 ** x) = x log 2), proved there.
"""

import sympy as sp

from . import Elementwise, register

exp2 = register(
    Elementwise(
        name="exp2",
        lean="AxiomFn.exp2",
        imports=(
            "Mathlib.Analysis.SpecialFunctions.Exp",
            "Mathlib.Analysis.SpecialFunctions.Log.Basic",
        ),
        lemmas=(
            "AxiomFn.exp2_add",
            "AxiomFn.exp2_two_mul",
            "AxiomFn.log_exp2",
            "AxiomFn.exp2_pos",
        ),
        expansions=("AxiomFn.exp2",),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.Integer(2) ** sp.sympify(x),
        defined=lambda x: True,
        numpy="exp2",
        jax="exp2",
        library="exp2.lean",
    )
)
