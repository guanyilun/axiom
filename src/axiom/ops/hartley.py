"""The discrete Hartley transform: a real Fourier transform that inverts itself."""

import sys

from ..array_ops import symbolic
from . import Composite, register_composite


def transform(x, xp):
    """Of the last axis of an array, by the FFT of NumPy or jax.numpy."""
    n = x.shape[-1]
    if n == 0:
        return x
    f = xp.fft.rfft(x, axis=-1)
    # The FFT of real data at n - k is the conjugate of that at k.
    rest = (f.real + f.imag)[..., 1 : (n + 1) // 2][..., ::-1]
    y = xp.concatenate([f.real - f.imag, rest], axis=-1)
    dtype = x.dtype if x.dtype.kind == "f" else y.dtype
    return (y / n**0.5).astype(dtype)


def _define(x):
    if symbolic(x):
        return x._axiom_hartley()
    # An array of JAX, or one it traces, exists only if JAX is loaded.
    jax = sys.modules.get("jax")
    if jax is not None and isinstance(x, jax.Array):
        return transform(x, jax.numpy)
    import numpy as np

    return transform(np.asarray(x), np)


hartley = register_composite(Composite(name="hartley", define=_define, path="hartley"))
