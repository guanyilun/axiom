"""Loops over an axis of arrays whose sizes are names, and loops with a condition.

Also reads and updates at a loop's index, which is always in range.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Literal

from .arrays import Length, Tuple
from .expressions import Expr, Var
from .types import (
    BOOL,
    COMPLEX,
    NUMBERS,
    REAL,
    Below,
    Mask,
    Product,
    Vector,
    array_of,
    entry_of,
    mappable,
    named,
    shape_of,
)


@dataclass(frozen=True)
class At(Expr):
    """The entry of a vector, the row of a matrix, or the matrix of a stack, at a
    loop's index.

    The sort of an index names the size it stays below, which must be the size
    of the array, so the entry exists.
    """

    arg: Expr
    index: Expr

    @property
    def sort(self):
        sort = self.arg.sort
        return array_of(shape_of(sort)[1:], sort.entry)

    @property
    def children(self):
        return self.arg, self.index

    def __post_init__(self):
        self._inherit_space(self.arg, self.index)
        _inside(self.arg.sort, self.index.sort)


@dataclass(frozen=True)
class PutAt(Expr):
    """The array with the entry or row at a loop's index replaced. A number
    fills a whole row."""

    arg: Expr
    index: Expr
    value: Expr

    @property
    def sort(self):
        return self.arg.sort

    @property
    def children(self):
        return self.arg, self.index, self.value

    def __post_init__(self):
        self._inherit_space(self.arg, self.index, self.value)
        if not named(self.arg.sort):
            raise TypeError("expected a vector or a matrix with named sizes")
        _inside(self.arg.sort, self.index.sort)
        row = At(self.arg, self.index).sort
        if self.arg.sort.entry is REAL and entry_of(self.value.sort) is COMPLEX:
            raise TypeError("an array of real numbers cannot hold a complex one")
        if self.value.sort not in (self.arg.sort.entry, row):
            raise TypeError(f"expected {row} or a number, not {self.value.sort}")


def _inside(array, index):
    if not mappable(array) or not isinstance(index, Below):
        raise TypeError("expected an array with named sizes and a loop index")
    size = shape_of(array)[0]
    if index.size != size:
        raise TypeError(f"an index below {index.size} can leave an axis of size {size}")


@dataclass(frozen=True)
class Loop(Expr):
    """Steps index = 0, 1, ... below a bound, each computing the next states.

    A state is a number or an array with named sizes.

    ``stop`` is the length of an axis with a named size, or the index of an
    enclosing loop. ``step`` gives the next state, or a tuple of them.
    The value is ``output`` of the final states. With ``each`` it is instead
    ``output`` of the index and states at the start of every step: a vector, or
    for a predicate whether it holds at all steps.

    With ``each`` a loop can have no states. Its steps are then independent, as in
    ``vmap``. An output can also be a vector, a row of the resulting matrix, and a
    truth value per step stays one: the result is a Mask.
    """

    index: Var
    states: tuple[Var, ...]
    stop: Expr
    init: tuple[Expr, ...]
    step: Expr
    output: Expr
    each: bool = False

    def __post_init__(self):
        bound = (self.index, *self.states)
        if any(not isinstance(v, Var) for v in bound) or len(set(bound)) != len(bound):
            raise TypeError("a loop binds distinct variables")
        self._inherit_space(*bound, *self.children)
        if isinstance(self.stop, Length):
            size = self.stop.size
        elif isinstance(self.stop, Var) and isinstance(self.stop.sort, Below):
            size = self.stop.sort.size
        else:
            raise TypeError("a loop runs to the length of an axis or to an index")
        if not isinstance(size, str) or self.index.sort != Below(size):
            raise TypeError("a loop's index is below the size the loop runs to")
        sorts = tuple(s.sort for s in self.states)
        if not (sorts or self.each) or any(
            s not in NUMBERS and not named(s) for s in sorts
        ):
            raise TypeError("a loop carries numbers and arrays with named sizes")
        if tuple(e.sort for e in self.init) != sorts:
            raise TypeError("a loop starts from one value of each state's sort")
        if self.step.sort != (sorts[0] if len(sorts) == 1 else Product(sorts)):
            raise TypeError("a loop's step returns the sorts of its states")
        if not sorts and self.step != Tuple(()):
            raise TypeError("a loop without states has an empty step")
        kind = self.output.sort
        row = isinstance(kind, Vector) or isinstance(kind, Mask) and kind.cols is None
        rows = not sorts and row and isinstance(shape_of(kind)[0], str)
        if kind not in (*NUMBERS, BOOL) and not (
            rows or (named(kind) and not self.each)
        ):
            raise TypeError("a loop returns numbers or, at the end, an array")
        if isinstance(self.stop, Var) and self.each and not (sorts and kind is BOOL):
            raise TypeError("one value per step requires a loop over a vector")
        outside = [self.stop, *self.init] + ([] if self.each else [self.output])
        if any(self.index in e.free_variables for e in outside) or any(
            s in e.free_variables for e in (self.stop, *self.init) for s in self.states
        ):
            raise TypeError("a loop's variables are bound in its body only")

    @property
    def sort(self):
        kind = self.output.sort
        if not self.each or (kind is BOOL and self.states):
            return kind
        size = self.index.sort.size
        if kind is BOOL or isinstance(kind, Mask):
            return Mask(size, *shape_of(kind))
        return array_of((size, *shape_of(kind)), entry_of(kind))

    @property
    def children(self):
        return self.stop, *self.init, self.step, self.output

    @cached_property
    def free_variables(self) -> frozenset[Var]:
        inside = self.step.free_variables | self.output.free_variables
        return self.stop.free_variables.union(
            inside - {self.index, *self.states}, *(e.free_variables for e in self.init)
        )


@dataclass(frozen=True)
class While(Expr):
    """Steps repeated while a condition on the states holds.

    The value is ``output`` of the first states where the condition fails. There
    is one only if the loop stops, which is an obligation. The other kinds state
    obligations: that the loop "stops", and that the predicate ``output`` holds
    "always", at every states whose condition is evaluated.
    """

    states: tuple[Var, ...]
    condition: Expr
    init: tuple[Expr, ...]
    step: Expr
    output: Expr
    kind: Literal["value", "stops", "always"] = "value"

    def __post_init__(self):
        if any(not isinstance(v, Var) for v in self.states) or len(
            set(self.states)
        ) != len(self.states):
            raise TypeError("a loop binds distinct variables")
        self._inherit_space(*self.states, *self.children)
        if self.kind not in ("value", "stops", "always"):
            raise TypeError(f"unknown kind of loop {self.kind}")
        sorts = tuple(s.sort for s in self.states)
        if not sorts or any(s not in NUMBERS and not named(s) for s in sorts):
            raise TypeError("a loop carries numbers and arrays with named sizes")
        if tuple(e.sort for e in self.init) != sorts:
            raise TypeError("a loop starts from one value of each state's sort")
        if self.step.sort != (sorts[0] if len(sorts) == 1 else Product(sorts)):
            raise TypeError("a loop's step returns the sorts of its states")
        if self.condition.sort is not BOOL:
            raise TypeError("a loop continues while one truth value holds")
        kind = self.output.sort
        if kind is not BOOL and (
            self.kind != "value" or kind not in NUMBERS and not named(kind)
        ):
            raise TypeError("a loop returns numbers or arrays with named sizes")
        if any(s in e.free_variables for e in self.init for s in self.states):
            raise TypeError("a loop's variables are bound in its body only")

    @property
    def sort(self):
        return self.output.sort

    @property
    def children(self):
        return self.condition, *self.init, self.step, self.output

    @cached_property
    def free_variables(self) -> frozenset[Var]:
        inside = frozenset().union(
            *(e.free_variables for e in (self.condition, self.step, self.output))
        )
        return (inside - set(self.states)).union(*(e.free_variables for e in self.init))
