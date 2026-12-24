"""The square of a real number: x * x, total.

NumPy computes it as ``square``; the definition is the product used here,
which every layer follows.
"""

from . import Composite, register_composite

square = register_composite(
    Composite(name="square", define=lambda x: x * x, numpy="square")
)
