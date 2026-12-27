"""Explicitly execute trusted Python on symbolic scalar and vector inputs."""

from fractions import Fraction
from itertools import count

from .. import indexing, ops
from ..array_ops import symbolic
from ..core import (
    BOOL,
    COMPLEX,
    NUMBERS,
    At,
    Below,
    Binary,
    Cond,
    Constant,
    Expr,
    Eye,
    Fourier,
    Full,
    Get,
    Length,
    Let,
    Mask,
    Matrix,
    Power,
    Put,
    PutAt,
    Stack,
    Transpose,
    Tuple,
    Unary,
    Var,
    alike,
    complex_of,
    condition,
    entry_of,
    mappable,
    named,
    obligations,
    part_of,
    reduce,
    shape_of,
)
from ..program import Program, validate_inputs
from ..recording import active as _active


class _Tape:
    def __init__(self, parent: "_Tape | None" = None):
        self.bindings: list[tuple[Var, Expr]] = []
        self.closed = False
        # The tape around a branch, whose values the branch may use.
        self.parent = parent
        self.names = parent.names if parent else count()
        # Whether this states a loop invariant, which is proved but never run.
        self.invariant = parent.invariant if parent else False

    def sees(self, tape: "_Tape") -> bool:
        return tape is self or self.parent is not None and self.parent.sees(tape)

    def lookup(self, var: Var) -> Expr | None:
        """The value a recorded variable stands for."""
        found = next((e for v, e in self.bindings if v is var), None)
        return self.parent.lookup(var) if found is None and self.parent else found

    def operand(self, value) -> Expr:
        """A value in arithmetic, where a loop index is a real number."""
        expr = self.expression(value)
        return Unary("real", expr) if isinstance(expr.sort, Below) else expr

    def expression(self, value) -> Expr:
        if self.closed or _active.get() is not self:
            raise TypeError("symbolic value used outside its trace")
        if isinstance(value, _Proxy):
            if not self.sees(value._tape):
                raise TypeError(
                    "cannot combine values from different traces or branches"
                )
            return value._var
        if type(value) in (int, float, complex, Fraction):
            return Constant(value)
        raise TypeError(f"unsupported scalar operand: {type(value).__name__}")

    def record(self, expr: Expr):
        var = Var(f"v{next(self.names)}", expr.sort)
        self.bindings.append((var, expr))
        return _Proxy(self, var)

    def close(self, result) -> Expr:
        """The strict program computing result from these bindings."""
        if isinstance(result, tuple):
            raise TypeError("expected one result")
        body = self.program(result)
        self.closed = True
        return body

    def program(self, result) -> Expr:
        """As close, for a tuple or one of several results of the same bindings."""
        body = (
            Tuple(tuple(map(self.operand, result)))
            if isinstance(result, tuple)
            else self.operand(result)
        )
        # Strict lets keep discarded evaluations and share reused intermediates.
        for var, value in reversed(self.bindings):
            body = Let(var, value, body)
        return body


class _Proxy:
    __slots__ = ("_tape", "_var")

    def __init__(self, tape: _Tape, var: Var):
        self._tape = tape
        self._var = var

    @property
    def _recorder(self) -> _Tape:
        """Record where the operation runs: in a branch, on the branch's tape."""
        active = _active.get()
        return active if active is not None and active.sees(self._tape) else self._tape

    def __bool__(self):
        raise TypeError("symbolic values cannot control Python branches")

    def __getitem__(self, index):
        """Entries, rows and columns at literal indices or a loop's index and,
        in an invariant, x[:i]."""
        tape = self._recorder
        vector = tape.operand(self)
        if not mappable(vector.sort):
            raise TypeError("only arrays with named sizes have entries")
        if isinstance(index, slice) and not indexing.whole(index):
            from .loops import prefix

            return prefix(tape, self, index)
        return indexing.read(self, index if isinstance(index, tuple) else (index,))

    @property
    def at(self):
        """Updated copies, as in JAX: x.at[0].set(v)."""
        return indexing.At(self)

    def _axiom_axes(self):
        return len(shape_of(self._var.sort))

    def _axiom_update(self, index, name, value):
        return indexing.update(self, index, name, value)

    def _axiom_put(self, index, value):
        tape = self._recorder
        array, new = tape.operand(self), tape.operand(value)
        if entry_of(array.sort) is COMPLEX:
            new = complex_of(new)
        if type(index) is int:
            return tape.record(Put(array, index, new))
        return tape.record(PutAt(array, self._loop_index(index), new))

    def _axiom_full(self, value):
        """An array like this one whose every entry is one number."""
        tape = self._recorder
        value, sort = tape.operand(value), tape.operand(self).sort
        if entry_of(sort) is COMPLEX:
            value = complex_of(value)
        return tape.record(Full(value, sort))

    def _axiom_get(self, index):
        tape = self._recorder
        vector = tape.operand(self)
        if type(index) is int:
            return tape.record(Get(vector, index))
        return tape.record(At(vector, self._loop_index(index)))

    def _loop_index(self, index):
        if not isinstance(index, _Proxy) or not isinstance(index._var.sort, Below):
            raise TypeError(
                "an array with named sizes takes a literal index or a loop's index"
            )
        return self._recorder.expression(index)

    @property
    def shape(self):
        """The lengths of the axes, as in NumPy: x.shape[0] is n."""
        axes = range(len(shape_of(self._var.sort)))
        return tuple(self._axiom_length(k) for k in axes)

    @property
    def T(self):
        """The transpose, as in NumPy."""
        return self._recorder.record(Transpose(self._recorder.operand(self)))

    def _part(self, op):
        """A part of complex numbers; real ones are their own real part."""
        arg = self._recorder.operand(self)
        return self._recorder.record(part_of(op, arg))

    @property
    def real(self):
        """The real part, as in NumPy."""
        return self._part("real_part")

    @property
    def imag(self):
        """The imaginary part, as in NumPy."""
        return self._part("imag_part")

    def conj(self):
        """The complex conjugate, as in NumPy."""
        return self._part("conj")

    conjugate = conj

    def _binary(self, op, other, reverse=False):
        if hasattr(other, "_axiom_prefix"):
            return NotImplemented
        a, b = self._recorder.operand(self), self._recorder.operand(other)
        if reverse:
            a, b = b, a
        return self._recorder.record(Binary(op, *alike(a, b)))

    def _condition(self, op, other, reverse=False):
        """A comparison or connective, entrywise when an operand is a vector."""
        if hasattr(other, "_axiom_prefix"):
            return NotImplemented
        a, b = self._recorder.operand(self), self._recorder.operand(other)
        if reverse:
            a, b = b, a
        return self._recorder.record(condition(op, a, b))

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
        return self._recorder.record(Unary("neg", self._recorder.operand(self)))

    def _axiom_sum(self):
        return self._recorder.record(Unary("sum", self._recorder.operand(self)))

    def _axiom_reduce(self, reduction, axis):
        if not named(self._var.sort):
            raise TypeError(f"{reduction.name} expects an array")
        if reduction.running and axis is None and isinstance(self._var.sort, Matrix):
            raise TypeError(f"{reduction.name} of a matrix needs an axis")
        node = reduce(
            reduction.op, self._recorder.operand(self), axis, reduction.running
        )
        return self._recorder.record(node)

    def _axiom_axes(self):
        return len(shape_of(self._var.sort))

    def _axiom_fourier(self, kind, length=None):
        arg = self._recorder.operand(self)
        arg = arg if kind == "rfft" else complex_of(arg)
        size = None if length is None else length.size
        return self._recorder.record(Fourier(arg, kind, size))

    def _axiom_known_length(self):
        """The length of an array that this number was recorded as, or None."""
        found = self._recorder.lookup(self._var)
        return found if isinstance(found, Length) else None

    def _axiom_eye(self, length):
        return self._recorder.record(Eye(length))

    def _axiom_size(self, axis):
        axes = len(shape_of(self._var.sort))
        if type(axis) is not int or not -axes <= axis < axes:
            raise ValueError(f"axis {axis} is out of range for {axes} dimensions")
        return self._axiom_length(axis % axes)

    def _axiom_quantify(self, op):
        if self._var.sort is BOOL:
            return self
        return self._recorder.record(Unary(op, self._recorder.operand(self)))

    def _axiom_length(self, axis=None):
        """The size of an axis, or the number of entries."""
        arg = self._recorder.operand(self)
        if axis is None and isinstance(arg.sort, Matrix):
            return self._axiom_length(0) * self._axiom_length(1)
        if axis is None and isinstance(arg.sort, Stack):
            raise TypeError("the size of a stack of matrices needs an axis")
        return self._recorder.record(Length(arg, axis or 0))

    def _axiom_apply(self, name, args):
        """Record a registered function such as ``anp.sqrt`` on these arguments."""
        for arg in args:
            if hasattr(arg, "_axiom_prefix"):
                return arg._axiom_apply(name, args)
        operands = tuple(map(self._recorder.operand, args))
        if any(
            a.sort not in (*NUMBERS, BOOL)
            and not named(a.sort)
            and not isinstance(a.sort, Mask)
            for a in operands
        ):
            # Captured programs apply functions to scalars and to named sizes.
            raise TypeError(f"{name} expects scalars or arrays with named sizes")
        return self._recorder.record(ops.pointwise(name, operands))

    def __matmul__(self, other):
        a, b = self._recorder.operand(self), self._recorder.operand(other)
        if any(isinstance(x.sort, Matrix | Stack) for x in (a, b)):
            return self._recorder.record(Binary("matmul", *alike(a, b)))
        if not named(a.sort) or shape_of(b.sort) != shape_of(a.sort):
            raise TypeError("dot product expects two vectors of the same length")
        return (self * other)._axiom_sum()

    def __pow__(self, exponent):
        if named(self._var.sort) and type(exponent) is int and exponent == 2:
            return self * self
        base = self._recorder.operand(self)
        if base.sort not in NUMBERS:
            # Backends of captured programs support only powers of numbers.
            raise TypeError("expected a number as base and a natural exponent")
        return self._recorder.record(Power(base, exponent))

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
        return self._recorder.record(Unary("not", self._recorder.operand(self)))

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


def cond(pred, true_fun, false_fun, *operands):
    """One of two functions of the operands, as ``jax.lax.cond``.

    Only the selected function runs, so ``cond(x > 0, anp.log, zero, x)`` is
    defined for every x. ``anp.where`` evaluates both values instead.
    """
    if not isinstance(pred, _Proxy):
        if symbolic(pred):
            raise TypeError("cond is not available in this definition")
        # JAX itself stages a condition that is one of its traced arrays.
        if any(c.__name__ == "Tracer" for c in type(pred).__mro__):
            import jax

            return jax.lax.cond(pred, true_fun, false_fun, *operands)
        return (true_fun if pred else false_fun)(*operands)
    outer = pred._recorder
    chosen = outer.operand(pred)

    def branch(fn):
        tape = _Tape(outer)
        token = _active.set(tape)
        try:
            return tape.close(fn(*operands))
        finally:
            tape.closed = True
            _active.reset(token)

    return outer.record(Cond(chosen, branch(true_fun), branch(false_fun)))


def capture_conditions(fn, inputs: tuple[Var, ...], result=()) -> tuple[Expr, ...]:
    """Run fn on the inputs, and on a result if given, for one or more conditions.

    ``result`` is one variable or a tuple of them. A comparison of whole arrays is
    one condition: that it holds for every entry.
    """
    tape = _Tape()
    token = _active.set(tape)
    try:
        args = [_Proxy(tape, x) for x in inputs]
        if isinstance(result, Var):
            args.append(_Proxy(tape, result))
        elif result:
            args.append(tuple(_Proxy(tape, x) for x in result))
        found = fn(*args)
        found = tuple(found) if isinstance(found, (tuple, list)) else (found,)
        if not found or any(
            not symbolic(p)
            or p._var.sort is not BOOL
            and not isinstance(p._var.sort, Mask)
            for p in found
        ):
            raise TypeError("expected a condition, such as a comparison, or several")
        return tuple(
            _needed(tape.program(p)) for p in [p._axiom_quantify("all") for p in found]
        )
    finally:
        tape.closed = True
        _active.reset(token)


def _needed(expr: Expr) -> Expr:
    """The expression without unused bindings that are defined everywhere.

    The others stay: Python computes them too, and they can be undefined.
    """
    if not isinstance(expr, Let):
        return expr
    body = _needed(expr.body)
    if expr.var in body.free_variables or obligations(expr.value):
        return Let(expr.var, expr.value, body)
    return body


def capture(fn, inputs: tuple[Var, ...]) -> Program:
    """Run fn once. The program describes only the observed arithmetic.

    Python side effects and purity are the caller's responsibility. Calls through
    ordinary Python helpers are inlined and carry no independent contract.
    """
    validate_inputs(inputs)
    if any(x.sort not in NUMBERS and not mappable(x.sort) for x in inputs):
        raise TypeError("capture expects numbers or arrays with named sizes")
    tape = _Tape()
    token = _active.set(tape)
    try:
        result = fn(*(_Proxy(tape, x) for x in inputs))
        body = tape.close(result)
    finally:
        tape.closed = True
        _active.reset(token)
    return Program(inputs, body)
