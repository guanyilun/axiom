"""The real inverse hyperbolic sine, defined for every real.

NumPy's ``arcsinh`` is total (nan only at nan), and Mathlib's ``Real.arsinh``
is total as well, so there is no domain condition. ``Real.sinh_arsinh``
recovers the argument and ``Real.arsinh_neg`` gives oddness; both are
unconditional, unlike the conditional ``Real.sin_arcsin``.
"""

import sympy as sp

from . import Elementwise, register

arcsinh = register(
    Elementwise(
        name="arcsinh",
        lean="Real.arsinh",
        imports=("Mathlib.Analysis.SpecialFunctions.Arsinh",),
        # Unconditional facts: Real.sinh_arsinh (sinh (arsinh x) = x) closes
        # the right-inverse claim and Real.arsinh_neg (arsinh (-x) = -arsinh x)
        # the oddness claim, with no guard hypotheses to discharge.
        lemmas=("Real.sinh_arsinh", "Real.arsinh_neg"),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=lambda x: sp.asinh(sp.sympify(x)),
        defined=lambda x: True,
        numpy="arcsinh",
        jax="arcsinh",
    )
)
