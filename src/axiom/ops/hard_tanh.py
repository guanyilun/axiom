"""Hard tanh: clamp each real to the interval [-1, 1]."""

from . import Composite, register_composite
from .maximum import maximum
from .minimum import minimum


def _hard_tanh(x):
    return maximum(minimum(x, 1), -1)


hard_tanh = register_composite(Composite(name="nn.hard_tanh", define=_hard_tanh))
