"""Where other libraries name functions registered here.

Each line exports one definition at further paths; the function, its facts and
its proofs are the same object (see ``alias`` in ``axiom.ops``).
"""

from . import alias

# jax.nn and scipy.special names of axiom.numpy functions.
alias("sigmoid", "nn.sigmoid", "scipy.special.expit", "lax.logistic")
alias("softplus", "nn.softplus")

# jax.lax names of axiom.numpy functions: the same real functions.
for _name in (
    "exp",
    "log",
    "sin",
    "cos",
    "tan",
    "tanh",
    "sinh",
    "cosh",
    "sqrt",
    "abs",
    "sign",
    "floor",
    "ceil",
    "cbrt",
    "square",
    "expm1",
    "log1p",
):
    alias(_name, f"lax.{_name}")
alias("maximum", "lax.max")
alias("minimum", "lax.min")
alias("power", "lax.pow")
alias("arcsin", "lax.asin")
alias("arctan", "lax.atan")
alias("arcsinh", "lax.asinh")
alias("arccosh", "lax.acosh")
alias("arctanh", "lax.atanh")
alias("arccos", "lax.acos")
alias("negative", "lax.neg")
# lax.rem is the truncated remainder, with the sign of the dividend.
alias("fmod", "lax.rem")

# jax.nn.swish is silu, jax.nn.hard_swish is hard_silu; jax.nn.logsumexp is scipy.special.logsumexp.
alias("nn.silu", "nn.swish")
alias("nn.hard_silu", "nn.hard_swish")
alias("scipy.special.logsumexp", "nn.logsumexp")
alias("exp2", "lax.exp2")
# numpy.remainder is numpy.mod.
alias("mod", "numpy.remainder")
