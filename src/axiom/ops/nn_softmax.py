"""Shares of a total: softmax, its logarithm, and standardized entries.

These take one vector. JAX also normalizes each row of a matrix, which needs
broadcasting, so a matrix is rejected.
"""

from ..array_ops import sum
from . import Composite, register_composite
from .exp import exp
from .log import log
from .mean import mean
from .sqrt import sqrt
from .var import var


def _vector(x):
    if getattr(x, "ndim", 1) != 1:
        raise TypeError("expected a vector")
    return x


softmax = register_composite(
    # The axis makes a matrix a type error here, not one distribution.
    Composite(name="nn.softmax", define=lambda x: exp(x) / sum(exp(_vector(x)), -1))
)
log_softmax = register_composite(
    Composite(
        name="nn.log_softmax", define=lambda x: x - log(sum(exp(_vector(x)), axis=-1))
    )
)
standardize = register_composite(
    Composite(
        name="nn.standardize",
        # JAX's default epsilon.
        define=lambda x: (x - mean(_vector(x), -1)) / sqrt(var(x) + 1e-05),
    )
)
