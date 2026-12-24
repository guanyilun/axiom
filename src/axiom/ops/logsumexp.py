"""Logarithm of the sum of exponentials of a vector, as scipy.special.logsumexp
(also jax.nn.logsumexp)."""

from ..array_ops import sum
from . import Composite, register_composite
from .exp import exp
from .log import log

logsumexp = register_composite(
    Composite(
        name="scipy.special.logsumexp",
        define=lambda x, axis=None: log(sum(exp(x), axis)),
        options=("axis",),
    )
)
