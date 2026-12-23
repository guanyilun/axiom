"""log1p: the natural logarithm of 1 + x, defined for x > -1.

Every layer follows the definition log(1 + x); float arrays run NumPy's
``log1p``, which keeps its accuracy near 0.
"""

from . import Composite, register_composite
from .log import log

log1p = register_composite(
    Composite(name="log1p", define=lambda x: log(1 + x), numpy="log1p")
)
