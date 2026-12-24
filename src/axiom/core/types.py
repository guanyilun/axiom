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
class Mask:
    """A truth value per entry of a vector, such as x > 0.

    A sort of its own, so whatever accepts real vectors rejects it.
    """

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
            raise TypeError("random values must be real scalars or symbolic vectors")


@dataclass(frozen=True)
class Space:
    """A symbolic finite-dimensional real space. Equal names denote one space."""

    name: str

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("space name must be a non-empty string")


@dataclass(frozen=True)
class DirectSum(Space):
    left: Space
    right: Space


@dataclass(frozen=True)
class _Singleton(Space):
    """A fixed one-dimensional space, distinct from any named symbolic space."""


ONE = _Singleton("1")


@dataclass(frozen=True)
class Linear:
    """Linear maps from ``domain`` to ``codomain``. Columns are maps from ``ONE``."""

    codomain: Space
    domain: Space


@dataclass(frozen=True)
class Product:
    """An ordered tuple of values, such as several returned predicates."""

    items: tuple


Sort = Scalar | Vector | Mask | Matrix | Random | Linear | Product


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
    if any(s is BOOL or isinstance(s, Mask) for s in (left, right)):
        raise TypeError("no arithmetic on predicates")
    if left == right:
        return left
    if (
        isinstance(left, Matrix)
        and isinstance(right, Matrix)
        and (left.rows, left.cols) == (right.rows, right.cols)
    ):
        # Entrywise operations preserve symmetry only when both operands have it.
        return Matrix(left.rows, left.cols, left.symmetric and right.symmetric)
    if left is REAL and isinstance(right, Vector | Matrix):
        return right
    if right is REAL and isinstance(left, Vector | Matrix):
        return left
    raise TypeError(f"incompatible arithmetic sorts: {left}, {right}")


def matmul(left: Sort, right: Sort) -> Sort:
    """Infer ``@`` for composed operators, matrices and inner products."""
    if isinstance(left, Random) or isinstance(right, Random):
        both = isinstance(left, Random) and isinstance(right, Random)
        if both and left.space is not right.space:
            raise TypeError("random inputs need a shared probability space")
        space = (left if isinstance(left, Random) else right).space
        value = matmul(
            left.value if isinstance(left, Random) else left,
            right.value if isinstance(right, Random) else right,
        )
        return Random(value, space)
    if isinstance(left, Linear) and isinstance(right, Linear):
        if left.domain != right.codomain:
            raise TypeError("cannot compose operators with different spaces")
        return Linear(left.codomain, right.domain)
    rows, inner = _outer_inner(left)
    cols, other = _outer_inner(right, last=False)
    if inner != other:
        raise ValueError("inner dimensions differ")
    if rows is None and cols is None:
        return REAL
    if rows is None or cols is None:
        return Vector(cols if rows is None else rows)
    return Matrix(rows, cols)


def _outer_inner(sort, last=True):
    """A matrix contributes rows (left) or columns (right); a vector only its length."""
    if isinstance(sort, Matrix):
        return (sort.rows, sort.cols) if last else (sort.cols, sort.rows)
    if isinstance(sort, Vector):
        return None, sort.length
    raise TypeError("matrix multiplication requires nonempty array operands")


_KINDS = {REAL: "real", INT: "integer", BOOL: "predicate"}


def kind_of(sort) -> str:
    """The stable serialized name of a sort's family."""
    if isinstance(sort, Scalar):
        return _KINDS[sort]
    if isinstance(sort, Linear):
        return "operator"
    if isinstance(sort, Vector | Matrix):
        return "array"
    if isinstance(sort, Mask):
        return "mask"
    if isinstance(sort, Random):
        return "random"
    if isinstance(sort, Product):
        return "tuple"
    raise TypeError(f"unknown sort: {sort}")


def shape_of(sort) -> tuple:
    """Spaces of an operator as (codomain, domain), or array dimensions."""
    if isinstance(sort, Linear):
        return (sort.codomain, sort.domain)
    if isinstance(sort, Vector | Mask):
        return (sort.length,)
    if isinstance(sort, Matrix):
        return (sort.rows, sort.cols)
    if isinstance(sort, Product):
        return sort.items
    return ()


def sort_named(kind: str, shape: tuple = ()) -> Sort:
    """Construct a sort from its serialized family and shape."""
    if kind in ("real", "integer", "predicate") and shape == ():
        return {v: k for k, v in _KINDS.items()}[kind]
    if kind == "operator":
        return Linear(*shape)
    if kind == "mask" and len(shape) == 1:
        return Mask(*shape)
    if kind == "array" and len(shape) == 1:
        return Vector(*shape)
    if kind == "array" and len(shape) == 2:
        return Matrix(*shape)
    if kind == "tuple":
        return Product(tuple(shape))
    raise ValueError(f"no sort named {kind} with shape {shape}")
