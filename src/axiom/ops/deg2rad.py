"""deg2rad: degrees to radians, x * pi / 180, total.

Mathlib has no name for it, so Axiom defines AxiomFn.deg2rad in
ops/lean/deg2rad.lean with its facts, including the period of 360 degrees.
deg2rad_add is proved there but left out of the rewrite facts: it would split
deg2rad (x + 360) before the period fact can apply; sums are proved by the
expansion stage instead.
"""

import sympy as sp

from . import Elementwise, register

deg2rad = register(
    Elementwise(
        name="deg2rad",
        lean="AxiomFn.deg2rad",
        imports=("Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic",),
        lemmas=(
            "AxiomFn.deg2rad_mul",
            "AxiomFn.deg2rad_zero",
            "AxiomFn.sin_deg2rad_add_360",
            "AxiomFn.cos_deg2rad_add_360",
        ),
        expansions=("AxiomFn.deg2rad",),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.pi * sp.sympify(x) / 180,
        defined=lambda x: True,
        numpy="deg2rad",
        jax="deg2rad",
        library="deg2rad.lean",
    )
)
