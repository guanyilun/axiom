"""The discrete Fourier transform of an array and its inverse, as in numpy.fft."""

import sys

from ..array_ops import symbolic
from . import Composite, register_composite


def transform(x, inverse, xp):
    """Of the last axis of an array, by the FFT of NumPy or jax.numpy."""
    if x.shape[-1] == 0:
        return x + 0j
    return (xp.fft.ifft if inverse else xp.fft.fft)(x)


def _along(x, inverse):
    """Of the last axis of an array of any kind."""
    if symbolic(x):
        return x._axiom_fourier(inverse)
    # An array of JAX, or one it traces, exists only if JAX is loaded.
    jax = sys.modules.get("jax")
    if jax is not None and isinstance(x, jax.Array):
        return transform(x, inverse, jax.numpy)
    import numpy as np

    return transform(np.asarray(x), inverse, np)


def _define(inverse):
    def define(x, n=None, axis=-1, norm=None):
        if n is not None:
            raise ValueError("a Fourier transform keeps the length: n is not supported")
        if norm not in (None, "backward"):
            raise ValueError("a Fourier transform supports the default norm only")
        axes = x._axiom_axes() if symbolic(x) else len(x.shape)
        if axes not in (1, 2):
            raise ValueError("a Fourier transform expects a vector or a matrix")
        if type(axis) is not int or not -axes <= axis < axes:
            raise ValueError(f"the array has no axis {axis!r} for a Fourier transform")
        if axis % axes == axes - 1:
            return _along(x, inverse)
        return _along(x.T, inverse).T

    return define


fft, ifft = (
    register_composite(
        Composite(
            name=name,
            define=_define(name == "ifft"),
            options=("n", "axis", "norm"),
            path=f"numpy.fft.{name}",
        )
    )
    for name in ("fft", "ifft")
)
