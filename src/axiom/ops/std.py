"""The population standard deviation: the square root of the variance."""

from . import Composite, register_composite
from .sqrt import sqrt
from .var import var

std = register_composite(
    Composite(name="std", define=lambda x: sqrt(var(x)), numpy="std")
)
