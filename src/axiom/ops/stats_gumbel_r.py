"""SciPy's right-skewed Gumbel distribution density functions."""

from . import Composite, register_composite
from .exp import exp
from .log import log


def _logpdf(x, loc, scale):
    return -(x - loc) / scale - exp((loc - x) / scale) - log(scale)


gumbel_r_logpdf = register_composite(
    Composite(
        name="scipy.stats.gumbel_r.logpdf",
        define=_logpdf,
        arity=3,
        defaults=(0, 1),
    )
)

gumbel_r_pdf = register_composite(
    Composite(
        name="scipy.stats.gumbel_r.pdf",
        define=lambda x, loc, scale: exp(_logpdf(x, loc, scale)),
        arity=3,
        defaults=(0, 1),
    )
)
