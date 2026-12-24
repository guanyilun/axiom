"""SciPy's left-skewed Gumbel distribution density functions."""

from . import Composite, register_composite
from .exp import exp
from .log import log


def _logpdf(x, loc, scale):
    # Keep each summand exactly aligned with the reference identity.
    return (x - loc) / scale - exp((x - loc) / scale) - log(scale)


gumbel_l_logpdf = register_composite(
    Composite(
        name="scipy.stats.gumbel_l.logpdf",
        define=_logpdf,
        arity=3,
        defaults=(0, 1),
    )
)

gumbel_l_pdf = register_composite(
    Composite(
        name="scipy.stats.gumbel_l.pdf",
        define=lambda x, loc, scale: exp(_logpdf(x, loc, scale)),
        arity=3,
        defaults=(0, 1),
    )
)
