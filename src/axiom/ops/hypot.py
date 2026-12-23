"""The Euclidean hypotenuse sqrt(x * x + y * y), total.

NumPy computes it as ``hypot``.  Mathlib's ``Real.sqrt`` of the sum of squares
is the definition every layer follows (``sqrt(x * x + y * y)``); Axiom states
it once as ``AxiomFn.hypot`` in ops/lean/hypot.lean with the facts its claims
use -- hypot(c, d) * hypot(c, d) = c * c + d * d, symmetry, hypot(c, 0) =
|c| -- proved there.  The definition unfolds to ``Real.sqrt (x * x + y * y)``
for goals that mix it with other functions.
"""

import sympy as sp

from ..core import REAL
from . import Elementwise, register

hypot = register(
    Elementwise(
        name="hypot",
        lean="AxiomFn.hypot",
        imports=("Mathlib.Analysis.Real.Sqrt",),
        lemmas=(
            "AxiomFn.hypot_mul_self",
            "AxiomFn.hypot_comm",
            "AxiomFn.hypot_zero",
        ),
        domain=lambda x, y: None,
        domain_text=lambda x, y: None,
        exact=lambda x, y: sp.sqrt(x * x + y * y),
        defined=lambda x, y: True,
        numpy="hypot",
        jax="hypot",
        params=(REAL, REAL),
        library="hypot.lean",
        expansions=("AxiomFn.hypot",),
    )
)
