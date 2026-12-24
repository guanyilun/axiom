"""Logarithm of the mean exponential of a vector."""

from ..array_ops import size
from . import Composite, register_composite
from .log import log
from .logsumexp import logsumexp

logmeanexp = register_composite(
    Composite(
        name="nn.logmeanexp",
        define=lambda x: logsumexp(x) - log(size(x)),
    )
)
