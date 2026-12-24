"""The negative of a real number: -x, total.

NumPy computes it as ``negative``; the definition is the subtraction used
here, 0 - x, which every layer follows. On arrays NumPy's kernel wraps
unsigned inputs the way it always does; exact values keep their signs.
"""

from . import Composite, register_composite

negative = register_composite(
    Composite(name="negative", define=lambda x: 0 - x, numpy="negative")
)
