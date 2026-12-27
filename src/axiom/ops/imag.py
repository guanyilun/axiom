"""The imaginary part of a complex number, 0 for a real one."""

from . import Composite, register_composite

imag = register_composite(Composite(name="imag", define=lambda z: z.imag))
