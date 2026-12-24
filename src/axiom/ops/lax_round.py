"""JAX's half-away-from-zero scalar rounding."""

import sympy as sp

from . import Elementwise, register


def _round_half_away(x):
    x = sp.sympify(x)
    return sp.sign(x) * sp.floor(sp.Abs(x) + sp.Rational(1, 2))


def _round_half_away_float(np, x):
    t = np.trunc(x)
    # inf - inf is nan here, and np.where then returns t.
    with np.errstate(invalid="ignore"):
        away = np.abs(x - t) >= 0.5
    return np.where(away, t + np.copysign(1.0, x), t)[()]


lax_round = register(
    Elementwise(
        name="lax_round",
        path="lax.round",
        lean="AxiomFn.roundHalfAway",
        library="round_half_away.lean",
        imports=(
            "Mathlib.Algebra.Order.Archimedean.Real.Basic",
            "Mathlib.Algebra.Order.Floor.Ring",
        ),
        lemmas=("AxiomFn.roundHalfAway_nonnegative", "AxiomFn.roundHalfAway_neg"),
        tactic=(
            "(simp_all [AxiomFn.roundHalfAway_nonnegative, AxiomFn.roundHalfAway_neg])"
        ),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=_round_half_away,
        defined=lambda x: True,
        numpy=_round_half_away_float,
        jax="lax.round",
    )
)
