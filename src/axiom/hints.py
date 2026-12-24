"""What a caller states to help prove the loops of a program."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class LoopHints:
    """Hints in the order of the loops outside other loops, or None for a loop.

    Lean proves them, so they add no assumption.
    """

    # What holds before each step, one per loop.
    invariants: tuple[Callable | None, ...] = ()
    # What is positive while a loop with a condition runs and drops by 1 or more
    # in every step, one per such loop.
    decreases: tuple[Callable | None, ...] = ()

    def __bool__(self):
        return bool(self.invariants or self.decreases)


NO_HINTS = LoopHints()


def loop_hints(invariant=None, decreases=None) -> LoopHints:
    """The hints of a call. A single loop needs no tuple."""

    def each(given, what):
        if given is None:
            return ()
        found = tuple(given) if isinstance(given, (tuple, list)) else (given,)
        if not all(fn is None or callable(fn) for fn in found):
            raise TypeError(what)
        return found

    return LoopHints(
        each(invariant, "an invariant is a function of the index, state and inputs"),
        each(decreases, "decreases is a function of the state and inputs"),
    )
