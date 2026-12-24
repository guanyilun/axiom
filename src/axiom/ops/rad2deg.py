"""rad2deg: radians to degrees, x * 180 / pi, total.

Mathlib has no name for it, so Axiom defines AxiomFn.rad2deg in
ops/lean/deg2rad.lean, beside deg2rad, with its facts, including that it undoes deg2rad.
"""

import sympy as sp

from . import Elementwise, register

rad2deg = register(
    Elementwise(
        name="rad2deg",
        lean="AxiomFn.rad2deg",
        imports=("Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic",),
        lemmas=(
            "AxiomFn.rad2deg_mul",
            "AxiomFn.rad2deg_deg2rad",
            "AxiomFn.deg2rad_rad2deg",
        ),
        expansions=("AxiomFn.rad2deg",),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: 180 * sp.sympify(x) / sp.pi,
        defined=lambda x: True,
        numpy="rad2deg",
        jax="rad2deg",
        library="deg2rad.lean",
    )
)
