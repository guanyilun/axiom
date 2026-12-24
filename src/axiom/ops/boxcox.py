"""The Box-Cox transform, defined for positive x."""

import sympy as sp

from ..core import REAL, Binary, Constant
from . import Elementwise, register


def _boxcox_exact(x, lam):
    x, lam = sp.sympify(x), sp.sympify(lam)
    return sp.log(x) if lam == 0 else (x**lam - 1) / lam


boxcox = register(
    Elementwise(
        name="boxcox",
        lean="AxiomFn.boxcox",
        imports=(
            "Mathlib.Analysis.SpecialFunctions.Pow.Real",
            "Mathlib.Analysis.SpecialFunctions.Log.Basic",
        ),
        lemmas=("AxiomFn.boxcox_zero", "AxiomFn.boxcox_one"),
        domain=lambda x, lam: Binary("lt", Constant(0), x),
        domain_text=lambda x, lam: f"(0 : ℝ) < {x}",
        exact=_boxcox_exact,
        defined=lambda x, lam: x > 0,
        numpy=lambda np, x, lam: np.where(
            lam == 0, np.log(x), (np.power(x, lam) - 1) / lam
        ),
        jax="scipy.special.boxcox",
        valid=lambda jnp, x, lam: x > 0,
        params=(REAL, REAL),
        path="scipy.special.boxcox",
        library="boxcox.lean",
        expansions=("AxiomFn.boxcox",),
    )
)
