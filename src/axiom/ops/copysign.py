"""The magnitude of the first argument with the sign of the second."""

import sympy as sp

from ..core import REAL
from . import Elementwise, register

copysign = register(
    Elementwise(
        name="copysign",
        lean="AxiomFn.copysign",
        imports=("Mathlib.Data.Real.Basic",),
        lemmas=(
            "AxiomFn.copysign_nonneg",
            "AxiomFn.copysign_neg",
            "AxiomFn.abs_copysign",
            "AxiomFn.copysign_self",
        ),
        domain=lambda x, y: None,
        domain_text=lambda x, y: None,
        exact=lambda x, y: sp.Abs(sp.sympify(x)) if y >= 0 else -sp.Abs(sp.sympify(x)),
        defined=lambda x, y: True,
        numpy="copysign",
        jax="copysign",
        params=(REAL, REAL),
        library="copysign.lean",
    )
)
