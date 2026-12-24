"""Logistic distribution density functions (SciPy-compatible parameterization)."""

from . import Composite, register_composite
from .exp import exp
from .log import log


def _logpdf(x, loc, scale):
    z = (x - loc) / scale
    return -z - 2 * log(1 + exp(-z)) - log(scale)


logpdf = register_composite(
    Composite(
        name="scipy.stats.logistic.logpdf",
        define=_logpdf,
        arity=3,
        defaults=(0, 1),
    )
)

pdf = register_composite(
    Composite(
        name="scipy.stats.logistic.pdf",
        define=lambda x, loc, scale: exp(_logpdf(x, loc, scale)),
        arity=3,
        defaults=(0, 1),
    )
)
