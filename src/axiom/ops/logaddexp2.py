"""Base-2 log-add-exp: log2(2**x + 2**y)."""

import sympy as sp

from ..core import REAL
from . import Elementwise, register

logaddexp2 = register(
    Elementwise(
        name="logaddexp2",
        lean="AxiomFn.logaddexp2",
        imports=(
            "Mathlib.Analysis.SpecialFunctions.Exp",
            "Mathlib.Analysis.SpecialFunctions.Log.Basic",
        ),
        lemmas=(
            "AxiomFn.logaddexp2_symm",
            "AxiomFn.logaddexp2_self",
            "AxiomFn.exp_logaddexp2",
        ),
        domain=lambda x, y: None,
        domain_text=lambda x, y: None,
        exact=lambda x, y: sp.log(2 ** sp.sympify(x) + 2 ** sp.sympify(y), 2),
        defined=lambda x, y: True,
        numpy="logaddexp2",
        jax="logaddexp2",
        params=(REAL, REAL),
        library="logaddexp2.lean",
    )
)
