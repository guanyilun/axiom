"""The smaller of two reals, entrywise for arrays."""

import sympy as sp

from ..core import REAL
from . import Elementwise, register

minimum = register(
    Elementwise(
        name="minimum",
        lean="min",
        imports=(),
        lemmas=(),
        domain=lambda a, b: None,
        domain_text=lambda a, b: None,
        exact=lambda a, b: sp.Min(sp.sympify(a), sp.sympify(b)),
        defined=lambda a, b: True,
        numpy="minimum",
        jax="minimum",
        params=(REAL, REAL),
        # Case on which argument is smaller, then use the order facts.
        tactic=(
            "(simp only [max_def, min_def] <;> split_ifs"
            " <;> first | rfl | ring1 | linarith | nlinarith)"
        ),
    )
)
