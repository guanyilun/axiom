"""The identity matrix, as numpy.eye."""

from . import Composite, register_composite


def _known(n):
    return n._axiom_known_length() if hasattr(n, "_axiom_known_length") else None


def _eye(n):
    if not hasattr(n, "_axiom_eye"):
        import numpy as np

        return np.eye(n)
    if (length := _known(n)) is None:
        raise ValueError(
            "eye needs a size that is the length of an array: eye(x.shape[0])"
        )
    return n._axiom_eye(length)


class _Identity(Composite):
    def evaluate(self, n):
        """Exact entries."""
        from fractions import Fraction

        if type(n) is not int or n < 0:
            raise ValueError("eye needs a natural number")
        return tuple(tuple(Fraction(i == j) for j in range(n)) for i in range(n))


eye = register_composite(_Identity(name="eye", define=_eye))
