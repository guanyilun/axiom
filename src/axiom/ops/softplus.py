"""softplus: the smooth maximum of 0 and x, log(1 + exp(x)), total.

NumPy computes it as ``logaddexp(0, x)``; the definition is the composite of
log and exp used here, which every layer follows.
"""

from . import Composite, register_composite
from .exp import exp
from .log import log

softplus = register_composite(
    # NumPy's logaddexp takes two arguments, so arrays run the definition.
    Composite(name="softplus", define=lambda x: log(1 + exp(x)), numpy=None)
)
