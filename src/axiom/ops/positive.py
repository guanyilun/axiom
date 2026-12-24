"""The unary plus of a real number: x, total.

NumPy computes it as ``positive`` (unary plus); the definition is the
argument itself, which every layer follows.
"""

from . import Composite, register_composite

positive = register_composite(
    Composite(name="positive", define=lambda x: x, numpy="positive")
)
