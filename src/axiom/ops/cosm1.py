"""SciPy's cos(x) - 1, defined for every real."""

from . import Composite, register_composite
from .cos import cos

cosm1 = register_composite(
    Composite(name="scipy.special.cosm1", define=lambda x: cos(x) - 1)
)
