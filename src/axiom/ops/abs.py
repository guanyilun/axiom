"""The absolute value of a real number, or the modulus of a complex one."""

import sympy as sp

from ..core import Let, Unary, Var
from . import Elementwise, pointwise, register


def _modulus(z):
    """|z| is hypot of the real and imaginary parts."""
    var = Var("z", z.sort)
    parts = Unary("real_part", var), Unary("imag_part", var)
    return Let(var, z, pointwise("hypot", parts))


abs = register(
    Elementwise(
        name="abs",
        lean="abs",
        imports=(),
        lemmas=("abs_mul", "abs_nonneg", "abs_mul_abs_self", "sq_abs", "abs_abs"),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.Abs(sp.sympify(x)),
        defined=lambda x: True,
        numpy="abs",
        jax="abs",
        complex=_modulus,
    )
)
