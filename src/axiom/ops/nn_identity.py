"""Identity function under axiom.nn."""

from . import Composite, register_composite

identity = register_composite(
    Composite(name="nn.identity", define=lambda x: x, numpy=None)
)
