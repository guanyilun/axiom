"""Log-odds on (0, 1); array kernels mirror JAX's -inf/+inf/nan outputs outside."""

import sympy as sp

from ..core import Binary, Constant
from . import Elementwise, register

logit = register(
    Elementwise(
        name="logit",
        lean="AxiomFn.logit",
        imports=("Mathlib.Analysis.SpecialFunctions.Log.Basic",),
        lemmas=(
            "AxiomFn.logit_eq",
            "AxiomFn.logit_sigmoid",
            "AxiomFn.sigmoid_lt_one",
            "AxiomFn.sigmoid_lt_one'",
        ),
        library="logit.lean",
        tactic="first | (rw [AxiomFn.logit_sigmoid]) | simp_all [AxiomFn.logit_eq]",
        domain=lambda x: Binary(
            "and", Binary("lt", Constant(0), x), Binary("lt", x, Constant(1))
        ),
        domain_text=lambda x: f"(0 : ℝ) < {x} ∧ {x} < 1",
        exact=lambda x: sp.log(sp.sympify(x) / (1 - sp.sympify(x))),
        defined=lambda x: 0 < x < 1,
        numpy=lambda np, x: np.log(x / (1 - x)),
        jax="scipy.special.logit",
        valid=lambda jnp, x: (x > 0) & (x < 1),
        path="scipy.special.logit",
    )
)
