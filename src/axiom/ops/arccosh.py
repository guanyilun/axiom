"""The real inverse hyperbolic cosine, defined for arguments at least 1."""

import sympy as sp

from ..core import Binary, Constant
from . import Elementwise, register


def _exact(x):
    """SymPy's acosh; the logarithm form when the radical folds.

    SymPy's simplify cannot relate acosh 2 to log (2 + sqrt 3), while
    acosh (5/4) stays unevaluated and simplify does not see it as log 2.
    So return Real.arcosh's defining logarithm when it evaluates (the
    radical is rational: arcosh 1 = 0, arcosh (5/4) = log 2) and SymPy's
    acosh elsewhere, which is the form the reference points use.
    """
    x = sp.sympify(x)
    radical = sp.sqrt(x * x - 1)
    return sp.log(x + radical) if radical.is_Rational else sp.acosh(x)


arccosh = register(
    Elementwise(
        name="arccosh",
        lean="Real.arcosh",
        imports=("Mathlib.Analysis.SpecialFunctions.Arcosh",),
        # Real.cosh_arcosh needs 1 <= x, which simp does not discharge, so the
        # tactic below rewrites with it and closes the bound from the guard.
        lemmas=("Real.cosh_arcosh",),
        domain=lambda x: Binary("le", Constant(1), x),
        domain_text=lambda x: f"(1 : ℝ) ≤ {x}",
        exact=_exact,
        defined=lambda x: x >= 1,
        numpy="arccosh",
        jax="arccosh",
        valid=lambda jnp, x: x >= 1,
        # Claim 1: apply Real.cosh_arcosh and close its bound from the guard.
        # Claim 2: unfold the logarithmic definition; `← pow_two` folds the
        # implementation's x * x into the x ^ 2 of the defining equation and
        # the two sides coincide. Both branches fail cleanly on goals without
        # their pattern, so the false claims 3 and 4 stay unproved.
        tactic=(
            "((first | (rw [Real.cosh_arcosh] <;> first | assumption | linarith"
            " | nlinarith | grind)"
            " | (simp only [Real.arcosh, ← pow_two] <;> first | rfl | ring_nf"
            " | linarith | nlinarith | grind)))"
        ),
    )
)
