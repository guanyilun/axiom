"""What currently records calls, so operations need not know the frontends."""

from collections.abc import Callable
from contextvars import ContextVar
from fractions import Fraction

from .core import Pointwise

# The tape of the running capture.
active: ContextVar = ContextVar("axiom_trace", default=None)
# The source reader's counterpart of a capture: while it runs a composite's
# Python definition, a call on constants becomes a node it builds.
constant_calls: ContextVar[Callable | None] = ContextVar(
    "axiom_constant_calls", default=None
)
# Calls of @ax.verified components: a list to add to, or a function to run.
component_calls: ContextVar = ContextVar("axiom_calls", default=None)


def capturing() -> bool:
    """Whether a capture is running in this context."""
    tape = active.get()
    return tape is not None and not tape.closed


def record_constant_call(name, args):
    """During a capture or while the source reader runs a composite, a
    registered function of constants (anp.log(2), anp.arctan(1)) is a term of
    the program, not a float. None otherwise or for arrays."""
    if not all(type(a) in (int, float, Fraction, bool) for a in args):
        return None
    build = constant_calls.get()
    if build is not None:
        return build(name, args)
    tape = active.get()
    if tape is None or tape.closed:
        return None
    return tape.record(Pointwise(name, tuple(map(tape.operand, args))))
