"""Loops over the entries of vectors of length n."""

from dataclasses import dataclass
from functools import cached_property

from .expressions import Expr, Var
from .types import BOOL, INT, REAL, Product, Vector


@dataclass(frozen=True)
class At(Expr):
    """The entry of a vector of length n at a loop's index.

    An index variable is bound by a loop that keeps it below n, so the entry
    exists.
    """

    arg: Expr
    index: Expr
    sort = REAL

    @property
    def children(self):
        return self.arg, self.index

    def __post_init__(self):
        self._inherit_space(self.arg, self.index)
        if self.arg.sort != Vector("n") or self.index.sort is not INT:
            raise TypeError("expected a vector of length n and a loop index")


@dataclass(frozen=True)
class Loop(Expr):
    """Steps index = 0, 1, ... below a bound, each computing the next states.

    ``stop`` is a vector of length n, whose length is the bound, or the index
    of an enclosing loop. ``step`` gives the next state, or a tuple of them.
    The value is ``output`` of the final states. With ``each`` it is instead
    ``output`` of the index and states at the start of every step: a vector of
    length n, or for a predicate whether it holds at all steps.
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
        if self.index.sort is not INT:
            raise TypeError("a loop index is an integer")
        if self.stop.sort != Vector("n") and not (
            isinstance(self.stop, Var) and self.stop.sort is INT
        ):
            raise TypeError("a loop runs over a vector of length n or to an index")
        sorts = tuple(s.sort for s in self.states)
        if not sorts or any(s is not REAL for s in sorts):
            raise TypeError("a loop carries real scalars")
        if tuple(e.sort for e in self.init) != sorts:
            raise TypeError("a loop starts from one real scalar per state")
        if self.step.sort != (REAL if len(sorts) == 1 else Product(sorts)):
            raise TypeError("a loop's step returns the sorts of its states")
        if self.output.sort is not REAL and self.output.sort is not BOOL:
            raise TypeError("a loop returns real scalars")
        if self.each and self.output.sort is REAL and self.stop.sort is INT:
            raise TypeError("one value per step requires a loop over a vector")
        outside = [self.stop, *self.init] + ([] if self.each else [self.output])
        if any(self.index in e.free_variables for e in outside) or any(
            s in e.free_variables for e in (self.stop, *self.init) for s in self.states
        ):
            raise TypeError("a loop's variables are bound in its body only")

    @property
    def sort(self):
        return (
            Vector("n") if self.each and self.output.sort is REAL else self.output.sort
        )

    @property
    def children(self):
        return self.stop, *self.init, self.step, self.output

    @cached_property
    def free_variables(self) -> frozenset[Var]:
        inside = self.step.free_variables | self.output.free_variables
        return self.stop.free_variables.union(
            inside - {self.index, *self.states}, *(e.free_variables for e in self.init)
        )
