"""Truncation toward zero, with an exact integer-valued definition."""

import sympy as sp

from . import Elementwise, register

trunc = register(
    Elementwise(
        name="trunc",
        lean="AxiomFn.trunc",
        imports=(
            "Mathlib.Algebra.Order.Archimedean.Real.Basic",
            "Mathlib.Algebra.Order.Floor.Ring",
        ),
        lemmas=("AxiomFn.trunc_of_nonneg", "AxiomFn.trunc_of_neg"),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.sign(sp.sympify(x)) * sp.floor(sp.Abs(sp.sympify(x))),
        defined=lambda x: True,
        numpy="trunc",
        jax="trunc",
        library="trunc.lean",
        expansions=("AxiomFn.trunc",),
        tactic=(
            "(first"
            " | (rw [AxiomFn.trunc_of_nonneg] <;> (first | rfl | assumption | linarith | grind))"
            " | (rw [AxiomFn.trunc_of_neg] <;> (first | rfl | assumption | linarith | grind)))"
        ),
    )
)
