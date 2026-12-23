"""The population variance: the mean squared deviation from the mean.

Like NumPy's default (ddof=0), it divides by the length, so it is defined
for nonempty vectors.
"""

from . import Composite, register_composite
from .mean import mean

var = register_composite(
    Composite(name="var", define=lambda x: mean((x - mean(x)) ** 2), numpy="var")
)
