"""Laplace distribution density composites."""

from . import Composite, register_composite
from .abs import abs
from .exp import exp
from .log import log


def _logpdf(x, loc, scale):
    return -log(2 * scale) - abs(x - loc) / scale


logpdf = register_composite(
    Composite(
        name="scipy.stats.laplace.logpdf",
        define=_logpdf,
        arity=3,
        defaults=(0, 1),
    )
)

pdf = register_composite(
    Composite(
        name="scipy.stats.laplace.pdf",
        define=lambda x, loc, scale: exp(logpdf(x, loc, scale)),
        arity=3,
        defaults=(0, 1),
    )
)
