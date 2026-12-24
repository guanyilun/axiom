"""What a caller states to help prove the loops of a program."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class LoopHints:
    """Hints in the order of the loops outside other loops, or None for a loop.

    Each takes the loop and the program's inputs and returns expressions, so
    a backend never runs the caller's function. Lean proves them, so they add
    no assumption.
    """

    # What holds before each step, one per loop.
    invariants: tuple[Callable | None, ...] = ()
    # What is positive while a loop with a condition runs and drops by 1 or more
    # in every step, one per such loop.
    decreases: tuple[Callable | None, ...] = ()

    def __bool__(self):
        return bool(self.invariants or self.decreases)


NO_HINTS = LoopHints()
