"""Explicitly execute trusted Python on symbolic scalar and vector inputs."""

from contextvars import ContextVar
from fractions import Fraction

from ..core import (
    BOOL,
    REAL,
    Binary,
    Constant,
    Expr,
    Length,
    Let,
    Mask,
    Pointwise,
    Power,
    Unary,
    Var,
    Vector,
    condition,
)
from ..program import Program, validate_inputs


class _Tape:
    def __init__(self):
        self.bindings: list[tuple[Var, Expr]] = []
        self.closed = False

    def operand(self, value) -> Expr:
        if self.closed or _active.get() is not self:
            raise TypeError("symbolic value used outside its trace")
        if isinstance(value, _Proxy):
            if value._tape is not self:
                raise TypeError("cannot combine values from different traces")
            return value._var
        if type(value) in (int, float, Fraction):
            return Constant(value)
        raise TypeError(f"unsupported scalar operand: {type(value).__name__}")

    def record(self, expr: Expr):
        var = Var(f"v{len(self.bindings)}", expr.sort)
        self.bindings.append((var, expr))
        return _Proxy(self, var)


_active: ContextVar[_Tape | None] = ContextVar("axiom_trace", default=None)


def capturing() -> bool:
    """Whether a capture is running in this context."""
    tape = _active.get()
    return tape is not None and not tape.closed


# The source reader's counterpart of a capture: while it runs a composite's
# Python definition, a call on constants becomes a node it builds.
constant_calls: ContextVar = ContextVar("axiom_constant_calls", default=None)


def record_constant_call(name, args):
    """During a capture or while the source reader runs a composite, a
    registered function of constants (anp.log(2), anp.arctan(1)) is a term of
    the program, not a float. None otherwise or for arrays."""
    if not all(type(a) in (int, float, Fraction, bool) for a in args):
        return None
    build = constant_calls.get()
    if build is not None:
        return build(name, args)
    tape = _active.get()
    if tape is None or tape.closed:
        return None
    return tape.record(Pointwise(name, tuple(map(tape.operand, args))))


class _Proxy:
    __slots__ = ("_tape", "_var")

    def __init__(self, tape: _Tape, var: Var):
        self._tape = tape
        self._var = var

    def __bool__(self):
        raise TypeError("symbolic values cannot control Python branches")

    def _binary(self, op, other, reverse=False):
        a, b = self._tape.operand(self), self._tape.operand(other)
        if reverse:
            a, b = b, a
        return self._tape.record(Binary(op, a, b))

    def _condition(self, op, other, reverse=False):
        """A comparison or connective, entrywise when an operand is a vector."""
        a, b = self._tape.operand(self), self._tape.operand(other)
        if reverse:
            a, b = b, a
        return self._tape.record(condition(op, a, b))

    def __add__(self, other):
        return self._binary("add", other)

    def __radd__(self, other):
        return self._binary("add", other, True)

    def __sub__(self, other):
        return self._binary("sub", other)

    def __rsub__(self, other):
        return self._binary("sub", other, True)

    def __mul__(self, other):
        return self._binary("mul", other)

    def __rmul__(self, other):
        return self._binary("mul", other, True)

    def __truediv__(self, other):
        return self._binary("div", other)

    def __rtruediv__(self, other):
        return self._binary("div", other, True)

    def __neg__(self):
        return self._tape.record(Unary("neg", self._tape.operand(self)))

    def _axiom_sum(self):
        return self._tape.record(Unary("sum", self._tape.operand(self)))

    def _axiom_quantify(self, op):
        if self._var.sort is BOOL:
            return self
        return self._tape.record(Unary(op, self._tape.operand(self)))

    def _axiom_length(self):
        return self._tape.record(Length(self._tape.operand(self)))

    def _axiom_apply(self, name, args):
        """Record a registered function such as ``anp.sqrt`` on these arguments."""
        operands = tuple(map(self._tape.operand, args))
        if any(a.sort not in (REAL, BOOL, Vector("n"), Mask("n")) for a in operands):
            # Captured programs apply functions to scalars and vectors of length n.
            raise TypeError(f"{name} expects scalars or vectors of length n")
        return self._tape.record(Pointwise(name, operands))

    def __matmul__(self, other):
        a, b = self._tape.operand(self), self._tape.operand(other)
        if a.sort != Vector("n") or b.sort != a.sort:
            raise TypeError("dot product expects two vectors of the same length")
        return (self * other)._axiom_sum()

    def __pow__(self, exponent):
        if self._var.sort == Vector("n") and type(exponent) is int and exponent == 2:
            return self * self
        base = self._tape.operand(self)
        if base.sort is not REAL:
            # Backends of captured programs support only real powers.
            raise TypeError("expected a real base and a natural exponent")
        return self._tape.record(Power(base, exponent))

    def __and__(self, other):
        """Both conditions, as NumPy writes (a > 0) & (b > 0)."""
        return self._condition("and", other)

    def __rand__(self, other):
        return self._condition("and", other, True)

    def __or__(self, other):
        return self._condition("or", other)

    def __ror__(self, other):
        return self._condition("or", other, True)

    def __invert__(self):
        return self._tape.record(Unary("not", self._tape.operand(self)))

    def __eq__(self, other):
        return self._condition("eq", other)

    def __ne__(self, other):
        return self._condition("ne", other)

    def __lt__(self, other):
        return self._condition("lt", other)

    def __le__(self, other):
        return self._condition("le", other)

    def __gt__(self, other):
        return self._condition("lt", other, True)

    def __ge__(self, other):
        return self._condition("le", other, True)


def capture(fn, inputs: tuple[Var, ...]) -> Program:
    """Run fn once. The program describes only the observed arithmetic.

    Python side effects and purity are the caller's responsibility. Calls through
    ordinary Python helpers are inlined and carry no independent contract.
    """
    validate_inputs(inputs)
    if any(x.sort not in (REAL, Vector("n")) for x in inputs):
        raise TypeError(
            "capture expects real scalars or vectors with shared symbolic length"
        )
    tape = _Tape()
    token = _active.set(tape)
    try:
        result = fn(*(_Proxy(tape, x) for x in inputs))
        body = tape.operand(result)
    finally:
        tape.closed = True
        _active.reset(token)

    # Strict lets preserve discarded evaluations and share reused intermediates.
    for var, value in reversed(tape.bindings):
        body = Let(var, value, body)
    return Program(inputs, body)
