"""The shifted Box-Cox transform, implemented through boxcox(x + 1, lam)."""

from . import Composite, register_composite
from .boxcox import boxcox


def _boxcox1p(x, lam):
    return boxcox(1 + x, lam)


boxcox1p = register_composite(
    Composite(
        name="scipy.special.boxcox1p",
        define=_boxcox1p,
        arity=2,
    )
)
