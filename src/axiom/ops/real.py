"""The real part of a complex number."""

from . import Composite, register_composite

real = register_composite(Composite(name="real", define=lambda z: z.real))
