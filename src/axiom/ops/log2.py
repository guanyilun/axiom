"""The base-2 logarithm, log x / log 2, defined for positive arguments.

Goals render it as ``Real.log x / Real.log 2`` (Mathlib's ``Real.logb 2 x``
by definition), so proofs use the facts about ``Real.log``.
"""

import sympy as sp

from ..core import Binary, Constant
from . import Elementwise, register

log2 = register(
    Elementwise(
        name="log2",
        # Goals mention it through Real.log, which also selects its facts.
        lean="Real.log",
        imports=("Mathlib.Analysis.SpecialFunctions.Log.Basic",),
        lemmas=("Real.log_mul", "Real.log_div", "Real.log_one"),
        domain=lambda x: Binary("lt", Constant(0), x),
        domain_text=lambda x: f"(0 : ℝ) < {x}",
        exact=lambda x: sp.log(sp.sympify(x), 2),
        defined=lambda x: x > 0,
        numpy="log2",
        jax="log2",
        valid=lambda jnp, x: x > 0,
        render=lambda x: f"(Real.log {x} / Real.log 2)",
    )
)
