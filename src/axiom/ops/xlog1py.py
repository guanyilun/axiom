"""SciPy's x log(1 + y), extended to zero for every y."""

from fractions import Fraction

import sympy as sp

from ..core import REAL, Binary, Constant
from . import Elementwise, register


def _domain(x, y):
    return Binary("or", Binary("eq", x, Constant(0)), Binary("lt", Constant(-1), y))


def _domain_text(x, y):
    return f"({x} = 0) ∨ (-1 < {y})"


def _exact(x, y):
    if x == 0:
        return Fraction(0)
    return sp.sympify(x) * sp.log(1 + sp.sympify(y))


def _defined(x, y):
    return x == 0 or y > -1


def _numpy(np, x, y):
    return np.where(x == 0, 0, x * np.log1p(y))


xlog1py = register(
    Elementwise(
        name="xlog1py",
        path="scipy.special.xlog1py",
        lean="AxiomFn.xlog1py",
        imports=("Mathlib.Analysis.SpecialFunctions.Log.Basic",),
        lemmas=("AxiomFn.xlog1py_zero",),
        expansions=("AxiomFn.xlog1py",),
        domain=_domain,
        domain_text=_domain_text,
        exact=_exact,
        defined=_defined,
        numpy=_numpy,
        jax="scipy.special.xlog1py",
        valid=lambda jnp, x, y: (x == 0) | (y > -1),
        params=(REAL, REAL),
        library="xlog1py.lean",
    )
)
