"""SciPy's Kullback-Leibler divergence kernel: rel_entr(x, y) - x + y."""

from . import Composite, register_composite
from .rel_entr import rel_entr

kl_div = register_composite(
    Composite(
        name="scipy.special.kl_div",
        define=lambda x, y: rel_entr(x, y) - x + y,
        arity=2,
    )
)
