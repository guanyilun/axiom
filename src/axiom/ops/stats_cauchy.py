"""SciPy's Cauchy distribution density functions."""

from . import Composite, register_composite
from .arctan import arctan
from .exp import exp
from .log import log


def _logpdf(x, loc, scale):
    z = (x - loc) / scale
    return -log(4 * arctan(1)) - log(scale) - log(1 + z**2)


logpdf = register_composite(
    Composite(
        name="scipy.stats.cauchy.logpdf",
        define=_logpdf,
        arity=3,
        defaults=(0, 1),
    )
)

pdf = register_composite(
    Composite(
        name="scipy.stats.cauchy.pdf",
        define=lambda x, loc, scale: exp(_logpdf(x, loc, scale)),
        arity=3,
        defaults=(0, 1),
    )
)
