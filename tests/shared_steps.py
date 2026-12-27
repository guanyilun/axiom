"""Functions in a module of their own, for tests/test_shared_functions.py."""

# ruff: noqa: F821 -- "n" denotes a symbolic length in Axiom annotations.
import axiom as ax
import axiom.numpy as xp

SCALE = 3


def weight(c):
    return 2 * c


def weighted(x: ax.Vector["n"], c) -> ax.Vector["n"]:
    """The kernels here have another function with the name weight."""
    return weight(c) * x


def total(x):
    return xp.sum(x)


def uses_a_constant(x):
    return SCALE * x
