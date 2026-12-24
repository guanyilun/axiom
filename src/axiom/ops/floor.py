"""The floor, the greatest integer not above its argument, as a real."""

import sympy as sp

from . import Elementwise, register

floor = register(
    Elementwise(
        name="floor",
        lean="Int.floor",
        imports=(
            "Mathlib.Algebra.Order.Archimedean.Real.Basic",
            "Mathlib.Algebra.Order.Floor.Ring",
        ),
        lemmas=(
            "Int.floor_add_one",
            "Int.floor_intCast",
            "Int.floor_add_intCast",
            # Push casts over the integer results: ⌊x⌋ + 1 as a real is
            # ↑⌊x⌋ + ↑1.
            "Int.cast_add",
            "Int.cast_one",
            "Int.cast_ofNat",
        ),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.floor(sp.sympify(x)),
        defined=lambda x: True,
        numpy="floor",
        jax="floor",
        # Int.floor lands in ℤ, so every rendered call casts its value to ℝ.
        render=lambda x: f"((Int.floor {x}) : ℝ)",
        tactic=(
            "((try simp only [Int.floor_add_one, Int.floor_intCast,"
            " Int.floor_add_intCast, Int.cast_add, Int.cast_one, Int.cast_ofNat]"
            " at *) <;> first | rfl | ring1 | (simp_all <;> grind) | grind)"
        ),
    )
)
