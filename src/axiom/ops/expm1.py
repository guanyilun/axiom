"""expm1: exp(x) - 1, total.

Every layer follows the definition; float arrays run NumPy's ``expm1``, which
keeps its accuracy near 0.
"""

from . import Composite, register_composite
from .exp import exp

expm1 = register_composite(
    Composite(name="expm1", define=lambda x: exp(x) - 1, numpy="expm1")
)
