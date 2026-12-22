"""Mathematical sorts. Probability spaces compare by identity, not display name."""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Literal


class Scalar(Enum):
    REAL = auto()
    INT = auto()
    BOOL = auto()


REAL, INT, BOOL = Scalar


def _dimension(n: int) -> None:
    if type(n) is not int or n <= 0:
        raise TypeError("expected a positive fixed dimension")


@dataclass(frozen=True)
class Vector:
    length: int | Literal["n"]

    def __post_init__(self):
        if self.length != "n":
            _dimension(self.length)


@dataclass(frozen=True)
class Matrix:
    rows: int
    cols: int
    symmetric: bool = False

    def __post_init__(self):
        _dimension(self.rows)
        _dimension(self.cols)
        if type(self.symmetric) is not bool or (
            self.symmetric and self.rows != self.cols
        ):
            raise TypeError("invalid symmetry declaration")


@dataclass(frozen=True, eq=False)
class ProbabilitySpace:
    """All inputs sampled together refer to one instance."""


@dataclass(frozen=True)
class Random:
    value: Scalar | Vector
    space: ProbabilitySpace

    def __post_init__(self):
        if not isinstance(self.space, ProbabilitySpace):
            raise TypeError("expected a probability space")
        if self.value is not REAL and self.value != Vector("n"):
            raise TypeError("first moments require real scalars or symbolic vectors")


Sort = Scalar | Vector | Matrix | Random


def arithmetic(left: Sort, right: Sort) -> Sort:
    """Infer pointwise arithmetic with scalar broadcasting and shared outcomes."""
    if isinstance(left, Random) or isinstance(right, Random):
        if isinstance(left, Random) and isinstance(right, Random):
            if left.space is not right.space:
                raise TypeError("random inputs need a shared probability space")
            return Random(arithmetic(left.value, right.value), left.space)
        if isinstance(left, Random):
            return Random(arithmetic(left.value, right), left.space)
        return arithmetic(right, left)
    if left is BOOL or right is BOOL:
        raise TypeError("no arithmetic on predicates")
    if left == right:
        return left
    if left is REAL and isinstance(right, Vector | Matrix):
        return right
    if right is REAL and isinstance(left, Vector | Matrix):
        return left
    raise TypeError(f"incompatible arithmetic sorts: {left}, {right}")
