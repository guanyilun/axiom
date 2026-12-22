"""Symbolic integers and named predicates of operator contracts."""

from dataclasses import dataclass

from .expressions import Expr as Term
from .types import BOOL, INT


@dataclass(frozen=True)
class Int(Term):
    """An unbounded mathematical integer, or a symbolic integer expression."""

    sort = INT
    name: str
    args: tuple = ()

    @property
    def children(self):
        return tuple(x for x in self.args if isinstance(x, Term))

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise TypeError("expected a variable name")

    def __bool__(self):
        raise TypeError("symbolic integer in Python control flow")

    def __add__(self, other):
        return Int("+", (self, integer(other)))

    def __radd__(self, other):
        return self + other

    def __mod__(self, divisor):
        if type(divisor) is not int or divisor <= 0:
            raise TypeError("expected a positive integer literal for the modulus")
        return Int("%", (self, divisor))

    def __sub__(self, other):
        return Int("-", (self, integer(other)))

    def __rsub__(self, other):
        return Int("-", (integer(other), self))

    def __le__(self, other):
        return Predicate("≤", (self, integer(other)))

    def __lt__(self, other):
        return Predicate("<", (self, integer(other)))

    def __ge__(self, other):
        return Predicate("≤", (integer(other), self))

    def __gt__(self, other):
        return Predicate("<", (integer(other), self))


def integer(x):
    if isinstance(x, Int) or type(x) is int:
        return x
    raise TypeError("expected an integer")


@dataclass(frozen=True)
class Predicate(Term):
    sort = BOOL
    op: str
    args: tuple

    @property
    def children(self):
        return tuple(x for x in self.args if isinstance(x, Term))

    def __bool__(self):
        raise TypeError(
            "symbolic predicates cannot drive Python control flow. Return a tuple for multiple conditions."
        )
