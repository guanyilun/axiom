"""Whether numbers agree within a tolerance, relative to the second one."""

from ..array_ops import all
from . import Composite, register_composite
from .abs import abs


def _close(a, b, rtol=1e-05, atol=1e-08):
    return abs(a - b) <= atol + rtol * abs(b)


isclose = register_composite(
    Composite(
        name="isclose",
        define=_close,
        numpy="isclose",
        arity=2,
        options=("rtol", "atol"),
    )
)
allclose = register_composite(
    Composite(
        name="allclose",
        define=lambda a, b, **tolerances: all(_close(a, b, **tolerances)),
        numpy="allclose",
        arity=2,
        options=("rtol", "atol"),
    )
)
