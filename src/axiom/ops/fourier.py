"""Discrete Fourier transforms of an array, as in numpy.fft."""

import sys

from ..array_ops import symbolic
from . import Composite, register_composite


def transform(x, kind, n, xp):
    """Of the last axis of an array, by the FFT of NumPy or jax.numpy. The whole
    transform has n entries."""
    if n == 0:
        # A sum over no entries is 0, and rfft has the entry 0 for every length.
        if kind == "rfft":
            return xp.zeros((*x.shape[:-1], 1), x.dtype) + 0j
        return x[..., :0].real if kind == "irfft" else x + 0j
    if kind == "irfft":
        # The result does not depend on these imaginary parts. Libraries may differ.
        k = xp.arange(n // 2 + 1)
        return xp.fft.irfft(xp.where((k == 0) | (2 * k == n), x.real, x), n)
    return getattr(xp.fft, kind)(x)


def _along(x, kind, n):
    """Of the last axis of an array of any kind."""
    if symbolic(x):
        return x._axiom_fourier(kind, n)
    # An array of JAX, or one it traces, exists only if JAX is loaded.
    jax = sys.modules.get("jax")
    if jax is not None and isinstance(x, jax.Array):
        xp = jax.numpy
    else:
        import numpy as xp

        x = xp.asarray(x)
    if n is None:
        n = x.shape[-1]
    elif x.shape[-1] != n // 2 + 1:
        raise ValueError(
            f"irfft to the length {n} takes {n // 2 + 1} entries, not {x.shape[-1]}"
        )
    return transform(x, kind, n, xp)


def _apply(x, kind, n, axis, norm):
    if norm not in (None, "backward"):
        raise ValueError("a Fourier transform supports the default norm only")
    axes = x._axiom_axes() if symbolic(x) else len(x.shape)
    if axes not in (1, 2):
        raise ValueError("a Fourier transform expects a vector or a matrix")
    if type(axis) is not int or not -axes <= axis < axes:
        raise ValueError(f"the array has no axis {axis!r} for a Fourier transform")
    if axis % axes == axes - 1:
        return _along(x, kind, n)
    return _along(x.T, kind, n).T


def _define(kind):
    def define(x, n=None, axis=-1, norm=None):
        if n is not None:
            raise ValueError("this transform takes the whole array: n is not supported")
        return _apply(x, kind, None, axis, norm)

    return define


def _irfft(y, n, axis=-1, norm=None):
    if symbolic(y):
        # Its size is part of the type of the result.
        n = n._axiom_known_length() if hasattr(n, "_axiom_known_length") else None
    if n is None:
        raise ValueError(
            "irfft needs the length of its result, which must be the length of an"
            " array: irfft(y, x.shape[-1])"
        )
    return _apply(y, "irfft", n, axis, norm)


class _Inverse(Composite):
    """irfft, whose length decides the shape of the result."""

    def evaluate(self, y, n, axis=-1, norm=None):
        """Exact values, with the length as that of another array."""
        from ..backends.exact import evaluate
        from ..core import COMPLEX, Length, Var, Vector, array_of
        from ..frontends.tracing import capture

        if n is None:
            return self.define(y, n)
        if type(n) is not int or n < 0:
            raise ValueError("irfft needs a natural number as length")
        rows = y and isinstance(y[0], tuple | list)
        shape = ("d", "n // 2 + 1") if rows else ("n // 2 + 1",)
        if axis in (0, -2):
            shape = shape[::-1]
        x, z = Var("x", Vector("n")), Var("z", array_of(shape, COMPLEX))
        program = capture(lambda z: _apply(z, "irfft", Length(x), axis, norm), (z,))
        value = tuple(map(tuple, y)) if rows else tuple(y)
        return evaluate(program.body, {x: (0,) * n, z: value})


fft, ifft, rfft = (
    register_composite(
        Composite(
            name=name,
            define=_define(name),
            options=("n", "axis", "norm"),
            path=f"numpy.fft.{name}",
        )
    )
    for name in ("fft", "ifft", "rfft")
)
irfft = register_composite(
    _Inverse(
        name="irfft",
        define=_irfft,
        arity=2,
        defaults=(None,),
        last="n",
        options=("axis", "norm"),
        path="numpy.fft.irfft",
    )
)
