"""The real cube root, total and odd: cbrt(-x) = -cbrt(x).

Mathlib has no real cube root (x ^ (1/3) is not odd), so Axiom defines one in
ops/lean/cbrt.lean with the facts its proofs use, all proved there.
"""

import sympy as sp

from . import Elementwise, register

cbrt = register(
    Elementwise(
        name="cbrt",
        lean="AxiomFn.cbrt",
        imports=("Mathlib.Analysis.SpecialFunctions.Pow.Real",),
        lemmas=("AxiomFn.cbrt_neg", "AxiomFn.cbrt_cube", "AxiomFn.cbrt_zero"),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.real_root(sp.sympify(x), 3),
        defined=lambda x: True,
        numpy="cbrt",
        jax="cbrt",
        library="cbrt.lean",
    )
)
