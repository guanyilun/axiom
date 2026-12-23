"""The rectified linear activation, max(x, 0)."""

from . import Composite, register_composite
from .maximum import maximum

relu = register_composite(
    Composite(name="nn.relu", define=lambda x: maximum(x, 0), numpy=None)
)
