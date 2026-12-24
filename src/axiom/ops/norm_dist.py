"""Normal distribution log-density and density composites."""

from . import Composite, register_composite
from .arctan import arctan
from .exp import exp
from .log import log


def _logpdf(x, loc, scale):
    delta = x - loc
    return -log(scale) - log(8 * arctan(1)) / 2 - (delta * delta) / (2 * scale * scale)


logpdf = register_composite(
    Composite(
        name="scipy.stats.norm.logpdf",
        define=_logpdf,
        arity=3,
        defaults=(0, 1),
    )
)

pdf = register_composite(
    Composite(
        name="scipy.stats.norm.pdf",
        define=lambda x, loc, scale: exp(logpdf(x, loc, scale)),
        arity=3,
        defaults=(0, 1),
    )
)
