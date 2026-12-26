"""The complex conjugate; a real number is its own."""

from . import Composite, register_composite

conj = register_composite(Composite(name="conj", define=lambda z: z.conjugate()))
