"""NaN-ignoring maximum of two values (for real inputs, ordinary maximum)."""

from . import Composite, register_composite
from .maximum import maximum

fmax = register_composite(
    Composite(name="fmax", define=lambda x, y: maximum(x, y), numpy="fmax", arity=2)
)
