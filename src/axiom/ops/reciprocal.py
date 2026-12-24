"""The reciprocal of a real number: 1 / x, defined except at 0.

Every layer follows the definition; float arrays run NumPy's ``reciprocal``,
which is NumPy's own meaning of the function.
"""

from . import Composite, register_composite

reciprocal = register_composite(
    Composite(name="reciprocal", define=lambda x: 1 / x, numpy="reciprocal")
)
