"""The base-10 logarithm, log x / log 10, defined for positive arguments.

Goals render it as ``Real.log x / Real.log 10`` (Mathlib's ``Real.logb 10 x``
by definition), so proofs use the facts about ``Real.log``.
"""

import sympy as sp

from ..core import Binary, Constant
from . import Elementwise, register

log10 = register(
    Elementwise(
        name="log10",
        # Goals mention it through Real.log, which also selects its facts.
        lean="Real.log",
        imports=("Mathlib.Analysis.SpecialFunctions.Log.Basic",),
        lemmas=("Real.log_mul", "Real.log_div", "Real.log_one"),
        domain=lambda x: Binary("lt", Constant(0), x),
        domain_text=lambda x: f"(0 : ℝ) < {x}",
        exact=lambda x: sp.log(sp.sympify(x), 10),
        defined=lambda x: x > 0,
        numpy="log10",
        jax="log10",
        valid=lambda jnp, x: x > 0,
        render=lambda x: f"(Real.log {x} / Real.log 10)",
    )
)
