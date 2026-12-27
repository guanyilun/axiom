"""Mathematical sorts. Probability spaces compare by identity, not display name."""

import re
from dataclasses import dataclass, replace
from enum import Enum, auto


class Scalar(Enum):
    REAL = auto()
    INT = auto()
    BOOL = auto()
    COMPLEX = auto()


REAL, INT, BOOL, COMPLEX = Scalar
# What the entries of an array can be.
NUMBERS = (REAL, COMPLEX)


_SIZE = re.compile(r"\s*([^\s/+]+)\s*(?://\s*([0-9]+)\s*)?(?:\+\s*([0-9]+)\s*)?")


def size_parts(size: str) -> tuple[str, int, int]:
    """The name n, the divisor k and the addend c of the size n // k + c."""
    found = _SIZE.fullmatch(size)
    if found is None or not found[1].isidentifier() or int(found[2] or 1) == 0:
        raise ValueError(
            f"a named size is an identifier or such as 'n // 2 + 1', not {size!r}"
        )
    return found[1], int(found[2] or 1), int(found[3] or 0)


def size_text(size: str) -> str:
    """The one way to write this size, so that equal text means an equal size."""
    name, divisor, addend = size_parts(size)
    text = name if divisor == 1 else f"{name} // {divisor}"
    return f"{text} + {addend}" if addend else text


def size_value(size: int | str, lengths) -> int | None:
    """A size where ``lengths`` gives the names, or None if it lacks the name."""
    if not isinstance(size, str):
        return size
    name, divisor, addend = size_parts(size)
    n = lengths.get(name)
    return None if n is None else n // divisor + addend


def _dimension(n: int | str) -> None:
    """A positive size, or a named size that may be any natural number."""
    if isinstance(n, str):
        try:
            if size_text(n) == n:
                return
        except ValueError:
            pass
    if type(n) is not int or n <= 0:
        raise TypeError("expected a positive fixed dimension or the name of a size")


def _entry(sort) -> None:
    if sort not in NUMBERS:
        raise TypeError("an array has real or complex entries")


@dataclass(frozen=True)
class Vector:
    length: int | str
    entry: Scalar = REAL

    def __post_init__(self):
        _dimension(self.length)
        _entry(self.entry)


@dataclass(frozen=True)
class Mask:
    """A truth value per entry of a vector, such as x > 0.

    A sort of its own, so whatever accepts real vectors rejects it. A matrix
    has one truth value per entry too, with its number of columns in ``cols``.
    """

    length: int | str
    cols: int | str | None = None

    def __post_init__(self):
        _dimension(self.length)
        if self.cols is not None:
            _dimension(self.cols)


@dataclass(frozen=True)
class Below:
    """Natural numbers below a named size: the index of a loop over it."""

    size: str

    def __post_init__(self):
        if not isinstance(self.size, str):
            raise TypeError("expected the name of a size")
        _dimension(self.size)


@dataclass(frozen=True)
class Matrix:
    rows: int | str
    cols: int | str
    symmetric: bool = False
    entry: Scalar = REAL

    def __post_init__(self):
        _dimension(self.rows)
        _dimension(self.cols)
        _entry(self.entry)
        if isinstance(self.rows, str) != isinstance(self.cols, str):
            raise TypeError("a matrix has two fixed sizes or two named ones")
        if type(self.symmetric) is not bool or (
            self.symmetric and (self.rows != self.cols or self.entry is not REAL)
        ):
            raise TypeError("invalid symmetry declaration")


ONE_MATRIX = "a stack of matrices is used one matrix at a time, with vmap"


@dataclass(frozen=True)
class Stack:
    """Matrices of the same named sizes, counted by the first axis.

    A sort of its own, so whatever accepts a vector or a matrix rejects it. A step
    of vmap takes one matrix of it.
    """

    count: str
    rows: str
    cols: str
    entry: Scalar = REAL

    def __post_init__(self):
        for size in (self.count, self.rows, self.cols):
            if not isinstance(size, str):
                raise TypeError("a stack of matrices has named sizes")
            _dimension(size)
        _entry(self.entry)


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


Sort = Scalar | Vector | Mask | Matrix | Stack | Below | Random | Linear | Product


def named(sort: Sort) -> bool:
    """Whether this is a real or complex array whose sizes are names."""
    return isinstance(sort, Vector | Matrix) and isinstance(shape_of(sort)[0], str)


def mappable(sort: Sort) -> bool:
    """Whether vmap can run over the first axis: a named array, or a stack of them."""
    return named(sort) or isinstance(sort, Stack)


def array_of(shape: tuple, entry: Scalar = REAL) -> "Scalar | Vector | Matrix | Stack":
    """The numbers of this shape. No axes are one number."""
    if not shape:
        return entry
    if len(shape) == 3:
        return Stack(*shape, entry)
    return Vector(*shape, entry) if len(shape) == 1 else Matrix(*shape, False, entry)


def entry_of(sort: Sort) -> Scalar | None:
    """REAL or COMPLEX for a number or an array of them, None for other sorts."""
    if isinstance(sort, Vector | Matrix):
        return sort.entry
    return sort if sort in NUMBERS else None


def size_names(sorts) -> tuple[str, ...]:
    """The names in the sizes of these sorts, in order of appearance."""
    return tuple(
        dict.fromkeys(
            size_parts(d)[0]
            for s in sorts
            if isinstance(s, Vector | Matrix | Stack | Mask)
            for d in shape_of(s)
            if isinstance(d, str)
        )
    )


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
    if isinstance(left, Stack) or isinstance(right, Stack):
        raise TypeError(ONE_MATRIX)
    if isinstance(left, Below) or isinstance(right, Below):
        # The result can lie outside the range of the index.
        raise TypeError("convert a loop's index to a number before arithmetic")
    if left == right:
        return left
    if (
        isinstance(left, Matrix)
        and isinstance(right, Matrix)
        and (left.rows, left.cols, left.entry) == (right.rows, right.cols, right.entry)
    ):
        # Entrywise operations preserve symmetry only when both operands have it.
        return replace(left, symmetric=left.symmetric and right.symmetric)
    # Real and complex numbers meet only through an explicit conversion.
    if isinstance(right, Vector | Matrix) and left is right.entry:
        return right
    if isinstance(left, Vector | Matrix) and right is left.entry:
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
    if left.entry is not right.entry:
        raise TypeError(f"incompatible arithmetic sorts: {left}, {right}")
    return array_of(tuple(d for d in (rows, cols) if d is not None), left.entry)


def _outer_inner(sort, last=True):
    """A matrix contributes rows (left) or columns (right); a vector only its length."""
    if isinstance(sort, Matrix):
        return (sort.rows, sort.cols) if last else (sort.cols, sort.rows)
    if isinstance(sort, Vector):
        return None, sort.length
    if isinstance(sort, Stack):
        raise TypeError(ONE_MATRIX)
    raise TypeError("matrix multiplication requires nonempty array operands")


_KINDS = {REAL: "real", INT: "integer", BOOL: "predicate", COMPLEX: "complex"}


def kind_of(sort) -> str:
    """The stable serialized name of a sort's family."""
    if isinstance(sort, Scalar):
        return _KINDS[sort]
    if isinstance(sort, Linear):
        return "operator"
    if isinstance(sort, Vector | Matrix | Stack):
        return "array" if sort.entry is REAL else "complex_array"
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
    if isinstance(sort, Vector) or (isinstance(sort, Mask) and sort.cols is None):
        return (sort.length,)
    if isinstance(sort, Mask):
        return (sort.length, sort.cols)
    if isinstance(sort, Matrix):
        return (sort.rows, sort.cols)
    if isinstance(sort, Stack):
        return (sort.count, sort.rows, sort.cols)
    if isinstance(sort, Product):
        return sort.items
    return ()


def sort_named(kind: str, shape: tuple = ()) -> Sort:
    """Construct a sort from its serialized family and shape."""
    if kind in _KINDS.values() and shape == ():
        return {v: k for k, v in _KINDS.items()}[kind]
    if kind == "operator":
        return Linear(*shape)
    if kind == "mask" and len(shape) in (1, 2):
        return Mask(*shape)
    if kind in ("array", "complex_array") and len(shape) in (1, 2, 3):
        return array_of(tuple(shape), REAL if kind == "array" else COMPLEX)
    if kind == "tuple":
        return Product(tuple(shape))
    raise ValueError(f"no sort named {kind} with shape {shape}")
