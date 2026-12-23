"""logaddexp: the log of a sum of exponentials, log(exp(x) + exp(y)), total.

NumPy's ``logaddexp(x, y)`` computes it without overflow, the same real
function. Mathlib has no two-argument logaddexp, so Axiom defines one in
ops/lean/logaddexp.lean with the facts its proofs use, all proved there.
"""

import sympy as sp

from ..core import REAL
from . import Elementwise, register

logaddexp = register(
    Elementwise(
        name="logaddexp",
        lean="AxiomFn.logaddexp",
        imports=(
            "Mathlib.Analysis.SpecialFunctions.Exp",
            "Mathlib.Analysis.SpecialFunctions.Log.Basic",
        ),
        lemmas=(
            "AxiomFn.logaddexp_comm",
            "AxiomFn.exp_logaddexp",
            "AxiomFn.logaddexp_self",
        ),
        expansions=("AxiomFn.logaddexp",),
        domain=lambda x, y: None,
        domain_text=lambda x, y: None,
        exact=lambda x, y: sp.log(sp.exp(sp.sympify(x)) + sp.exp(sp.sympify(y))),
        defined=lambda x, y: True,
        numpy="logaddexp",
        jax="logaddexp",
        library="logaddexp.lean",
        params=(REAL, REAL),
    )
)
