"""The normalized sinc: sin(pi * x) / (pi * x), and 1 at x = 0. Total.

This is NumPy's ``sinc``. Mathlib's ``Real.sinc`` is the unnormalized
``sin y / y`` (1 at 0), so the normalized sinc is ``Real.sinc (pi * x)``:
since pi != 0, ``pi * x = 0`` exactly when ``x = 0``, and elsewhere
``Real.sinc (pi * x) = sin (pi * x) / (pi * x)``. ``Real.sinc_neg`` gives
evenness and ``mul_neg`` normalizes ``pi * (0 - x)`` to ``-(pi * x)``.
"""

import sympy as sp

from . import Elementwise, register


def _exact(x):
    """``sin (pi * x) / (pi * x)``, and ``1`` at ``x = 0``: the defining formula.

    SymPy's ``sinc (pi * x)`` stays unevaluated at such points as ``1 / 3``
    while the reference entry compares by ``simplify``, so expand it here.
    """

    x = sp.sympify(x)
    return sp.Integer(1) if x.is_zero else sp.sin(sp.pi * x) / (sp.pi * x)


sinc = register(
    Elementwise(
        name="sinc",
        lean="Real.sinc",
        imports=(
            "Mathlib.Analysis.SpecialFunctions.Trigonometric.Sinc",
            "Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic",
        ),
        lemmas=(
            "Real.sinc_neg",
            "mul_neg",
        ),
        domain=lambda x: None,
        domain_text=lambda x: None,
        exact=_exact,
        defined=lambda x: True,
        numpy="sinc",
        jax="sinc",
        render=lambda x: f"(Real.sinc (Real.pi * ({x})))",
    )
)
