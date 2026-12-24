"""The ceiling, the least integer not below its argument, as a real."""

import sympy as sp

from . import Elementwise, register

ceil = register(
    Elementwise(
        name="ceil",
        lean="Int.ceil",
        imports=(
            "Mathlib.Algebra.Order.Archimedean.Real.Basic",
            "Mathlib.Algebra.Order.Floor.Ring",
        ),
        lemmas=(
            "Int.ceil_add_one",
            # Claim ceil x = 0 - floor (0 - x): zero_sub turns the floor's
            # argument into -x, floor_neg rewrites ⌊-x⌋ to -⌈x⌉ and the casts
            # push over the integer result.
            "Int.floor_neg",
            "Int.ceil_intCast",
            "Int.ceil_add_intCast",
            # Push casts over the integer results: ↑⌈x⌉ + 1 as a real is
            # ↑⌈x⌉ + ↑1, and ↑(-⌈x⌉) is -↑⌈x⌉.
            "Int.cast_add",
            "Int.cast_one",
            "Int.cast_neg",
            "Int.cast_ofNat",
        ),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.ceiling(sp.sympify(x)),
        defined=lambda x: True,
        numpy="ceil",
        jax="ceil",
        # Int.ceil lands in ℤ, so every rendered call casts its value to ℝ.
        render=lambda x: f"((Int.ceil {x}) : ℝ)",
        tactic=(
            "((try simp only [Int.ceil_add_one, Int.floor_neg,"
            " Int.ceil_intCast, Int.ceil_add_intCast, Int.cast_add, Int.cast_one,"
            " Int.cast_neg, Int.cast_ofNat] at *) <;> first | rfl | ring1"
            " | (simp_all <;> grind) | grind)"
        ),
    )
)
