"""Loops of ``jax.lax`` in captured programs, and prefixes for their invariants."""

from functools import partial

from ..array_ops import symbolic
from ..core import (
    BOOL,
    COMPLEX,
    NUMBERS,
    REAL,
    Below,
    Length,
    Loop,
    Mask,
    Stack,
    Tuple,
    Unary,
    Var,
    Vector,
    While,
    entry_of,
    mappable,
    named,
    shape_of,
)
from ..hints import LoopHints
from ..recording import active as _active
from ..recording import capturing
from .tracing import _Proxy, _Tape

# A loop with a literal count is written out, one step after the other.
MOST_STEPS = 1000


def _leaves(value):
    if isinstance(value, (tuple, list)):
        return [leaf for item in value for leaf in _leaves(item)]
    return [] if value is None else [value]


def _runs_in_jax(*values) -> bool:
    """Whether to call jax.lax: with arrays, outside a capture."""
    return not capturing() and any(hasattr(v, "shape") for v in _leaves(values))


def literal_steps(lower, upper) -> range:
    """The steps of a loop with literal bounds."""
    if type(lower) is not int or type(upper) is not int:
        raise TypeError("a loop runs between integers, or from 0 to a vector's length")
    steps = range(lower, upper)
    if len(steps) > MOST_STEPS:
        raise ValueError(f"a loop with a literal count has at most {MOST_STEPS} steps")
    return steps


def fori_loop(lower, upper, body_fun, init_val):
    """The state after ``val = body_fun(i, val)`` for i from lower to upper.

    As ``jax.lax.fori_loop``. In a captured program the bounds are literal
    integers, or 0 and the length of a vector such as ``x.shape[0]``, and the
    state is a real scalar, an array with named sizes or a tuple of them.
    """
    if not symbolic(upper):
        if _runs_in_jax(lower, upper, init_val):
            import jax

            return jax.lax.fori_loop(lower, upper, body_fun, init_val)
        value = init_val
        steps = literal_steps(lower, upper) if capturing() else range(lower, upper)
        for i in steps:
            value = body_fun(i, value)
        return value
    if type(lower) is not int or lower != 0:
        raise ValueError("a loop over a vector's length starts at 0")
    outer = upper._recorder
    stop = outer.expression(upper)
    if not isinstance(stop.sort, Below):
        stop = outer.lookup(stop)
        if not isinstance(stop, Length):
            raise TypeError("a loop runs to an array's length, such as x.shape[0]")
    final, _ = _loop(outer, stop, lambda i, value: (body_fun(i, value), None), init_val)
    return final


def scan(f, init, xs, length=None):
    """The final carry and the outputs of ``carry, y = f(carry, x)`` over xs.

    As ``jax.lax.scan``. In a captured program xs is a vector, a matrix, whose
    rows are the steps' x, or a tuple of them. Their sizes are names. The carry
    is a real scalar, an array with named sizes or a tuple of them, and y is None,
    a real scalar or a tuple of them.
    """
    arrays = _leaves(xs)
    if not any(map(symbolic, arrays)):
        if _runs_in_jax(init, xs):
            import jax

            return jax.lax.scan(f, init, xs, length)
        if xs is None:
            steps = [None] * len(literal_steps(0, length))
        else:
            steps = (
                list(zip(*xs, strict=True))
                if isinstance(xs, tuple)
                and any(isinstance(a, (tuple, list)) for a in xs)
                else list(xs)
            )
        carry, outputs = init, []
        for x in steps:
            carry, y = f(carry, x)
            outputs.append(y)
        if outputs and isinstance(outputs[0], tuple):
            return carry, tuple(zip(*outputs, strict=True))
        return carry, None if all(y is None for y in outputs) else tuple(outputs)
    if length is not None:
        raise TypeError("scan takes its length from its vectors")
    if not all(symbolic(a) and named(a._var.sort) for a in arrays):
        raise TypeError("scan runs over arrays with named sizes")
    outer = arrays[0]._recorder
    entries = tuple(xs) if isinstance(xs, (tuple, list)) else None

    def body(i, carry):
        return f(carry, xs[i] if entries is None else tuple(a[i] for a in entries))

    final, each = _loop(outer, Length(outer.expression(arrays[0])), body, init)
    check_outputs(e._var for e in _leaves(each))
    return final, each


def vmap(fun, in_axes=0):
    """fun applied to every row of its arguments, with the results stacked.

    As ``jax.vmap``. ``in_axes`` is 0 for the entries of a vector or the rows of a
    matrix, 1 for columns, None for an argument used whole, or a tuple with one of
    these per argument. Each result is a number, a vector or a condition.
    """

    def batched(*args):
        axes = mapped_axes(in_axes, len(args))
        arrays = [a for a, axis in zip(args, axes, strict=True) if axis is not None]
        if any(map(symbolic, arrays)):
            return _map_rows(fun, args, axes)
        if any(map(_is_jax, _leaves(args))):
            import jax

            return jax.vmap(fun, axes)(*args)
        import numpy as np

        moved = [
            a if axis is None else np.moveaxis(np.asarray(a), axis, 0)
            for a, axis in zip(args, axes, strict=True)
        ]
        sizes = {
            len(a) for a, axis in zip(moved, axes, strict=True) if axis is not None
        }
        if len(sizes) != 1:
            raise ValueError("vmap needs arguments with the same number of rows")
        if not (count := sizes.pop()):
            raise ValueError("the shape of the result is unknown without a row")

        def row(i):
            return fun(
                *(
                    a if axis is None else a[i]
                    for a, axis in zip(moved, axes, strict=True)
                )
            )

        found = [row(0)]
        if any(map(_is_jax, _leaves(found))):
            # The function uses a JAX array of its own, maybe while JAX traces it.
            import jax

            return jax.vmap(fun, axes)(*args)
        found += map(row, range(1, count))
        if isinstance(found[0], (tuple, list)):
            return type(found[0])(map(np.stack, zip(*found, strict=True)))
        return np.stack(found)

    return batched


def _is_jax(value) -> bool:
    return any(
        c.__module__.partition(".")[0] in ("jax", "jaxlib") for c in type(value).__mro__
    )


def mapped_axes(in_axes, count: int) -> tuple:
    """The axis of each argument that vmap runs over, or None."""
    axes = in_axes if isinstance(in_axes, tuple) else (in_axes,) * count
    if len(axes) != count:
        raise ValueError(f"in_axes has {len(axes)} entries for {count} arguments")
    if any(a is not None and (type(a) is not int or a not in (0, 1)) for a in axes):
        raise ValueError("vmap runs over axis 0 or 1, or None for a whole argument")
    if all(a is None for a in axes):
        raise ValueError("vmap needs an argument to run over")
    return axes


def check_mapped(sorts, axes) -> None:
    """Every argument that vmap runs over has the axis, and all the same size."""
    sizes = set()
    for sort, axis in zip(sorts, axes, strict=True):
        if axis is None:
            continue
        if not mappable(sort) or axis >= len(shape_of(sort)):
            raise TypeError(f"vmap over axis {axis} needs an array with that axis")
        if axis and isinstance(sort, Stack):
            raise TypeError("vmap runs over the first axis of a stack of matrices")
        sizes.add(shape_of(sort)[axis])
    if len(sizes) != 1:
        raise TypeError("vmap needs arguments with the same number of rows")


def check_outputs(outputs) -> None:
    """The outputs per step of scan. As the output of a loop with states, a condition
    would mean that it holds at every step."""
    if any(e.sort is BOOL or isinstance(e.sort, Mask) for e in outputs):
        raise TypeError(
            "scan returns numbers at each step: write anp.where(condition, 1, 0)"
        )


def rows_of(index: Var, stop: Length, output):
    """The result of vmap whose row at the index is this output."""
    sort = output.sort
    if isinstance(sort, Mask) and sort.cols is not None:
        raise TypeError("a function under vmap returns one condition: use anp.all")
    row = isinstance(sort, Vector | Mask) and isinstance(shape_of(sort)[0], str)
    if sort not in (*NUMBERS, BOOL) and not row:
        raise TypeError("a function under vmap returns numbers and vectors")
    return Loop(index, (), stop, (), Tuple(()), output, True)


def _map_rows(fun, args, axes):
    """Record vmap: one step per row, none of which uses another."""
    if any(
        axis is not None and not isinstance(a, _Proxy)
        for a, axis in zip(args, axes, strict=True)
    ):
        raise TypeError("vmap runs over arrays with named sizes")
    outer = next(a._recorder for a in args if isinstance(a, _Proxy))
    check_mapped([getattr(getattr(a, "_var", None), "sort", None) for a in args], axes)
    # Columns are the rows of the transpose.
    args = [a.T if axis == 1 else a for a, axis in zip(args, axes, strict=True)]
    first = next(a for a, axis in zip(args, axes, strict=True) if axis is not None)
    stop = Length(outer.expression(first))
    tape = _Tape(outer)
    index = Var("i", loop_index(stop))
    token = _active.set(tape)
    try:
        at = _Proxy(tape, index)
        y = fun(
            *(a if axis is None else a[at] for a, axis in zip(args, axes, strict=True))
        )
        outputs = [tape.program(e) for e in _leaves(y)]
    finally:
        tape.closed = True
        _active.reset(token)
    if not outputs or (isinstance(y, tuple) and len(outputs) != len(y)):
        raise TypeError("a function under vmap returns numbers and vectors")
    found = tuple(outer.record(rows_of(index, stop, e)) for e in outputs)
    return found if isinstance(y, (tuple, list)) else found[0]


def while_loop(cond_fun, body_fun, init_val):
    """The first of init_val, body_fun(init_val), ... where cond_fun fails.

    As ``jax.lax.while_loop``. In a captured program the state is a number,
    an array with named sizes or a tuple of them, and the program is defined only
    if the loop stops.
    """
    outer = _active.get()
    if outer is None or outer.closed:
        if _runs_in_jax(init_val):
            import jax

            return jax.lax.while_loop(cond_fun, body_fun, init_val)
        value = init_val
        while cond_fun(value):
            value = body_fun(value)
        return value
    single, starts, states = _states(outer, init_val)

    def run(fn):
        tape = _Tape(outer)
        held = tuple(_Proxy(tape, s) for s in states)
        token = _active.set(tape)
        try:
            value = fn(held[0] if single else held)
            if fn is body_fun and isinstance(value, (tuple, list)) == single:
                raise TypeError("a loop's step returns a state like the one it takes")
            return tape.program(tuple(value) if isinstance(value, list) else value)
        finally:
            tape.closed = True
            _active.reset(token)

    condition, step = run(cond_fun), run(body_fun)
    final = tuple(
        outer.record(While(states, condition, starts, step, s)) for s in states
    )
    return final[0] if single else final


def _states(outer, init):
    """Whether a loop has one state, its start and the variables of its body."""
    single = not isinstance(init, (tuple, list))
    starts = tuple(map(outer.operand, (init,) if single else init))
    check_states(starts)
    return single, starts, tuple(Var(f"s{k}", e.sort) for k, e in enumerate(starts))


def check_states(starts):
    """What a loop can carry."""
    if not starts or any(e.sort not in NUMBERS and not named(e.sort) for e in starts):
        raise TypeError(
            "a loop carries a number, an array with named sizes or a tuple of them"
        )


def loop_index(stop) -> Below:
    """The sort of the index of a loop to this length or enclosing index."""
    if isinstance(stop, Var):
        return stop.sort
    if not isinstance(stop.size, str):
        raise TypeError("a loop here runs over an axis with a named size")
    return Below(stop.size)


def _loop(outer: _Tape, stop, body, init):
    """Record a loop of body(i, state) = (state, output per step)."""
    single, starts, states = _states(outer, init)
    tape = _Tape(outer)
    index = Var("i", loop_index(stop))
    held = tuple(_Proxy(tape, s) for s in states)
    token = _active.set(tape)
    try:
        value, y = body(_Proxy(tape, index), held[0] if single else held)
        if isinstance(value, (tuple, list)) == single:
            raise TypeError("a loop's step returns a state like the one it takes")
        step = tape.program(value if single else tuple(value))
        outputs = [tape.program(e) for e in _leaves(y)]
    finally:
        tape.closed = True
        _active.reset(token)

    def record(output, each=False):
        return outer.record(Loop(index, states, stop, starts, step, output, each))

    final = tuple(map(record, states))
    each = tuple(record(output, True) for output in outputs)
    if y is not None and not isinstance(y, (tuple, list)):
        (each,) = each
    return final[0] if single else final, None if y is None else each


class _Prefix:
    """The entries of vectors below an index, such as x[:i] in an invariant.

    Arithmetic and functions apply to each entry. A sum is the loop that adds
    them, so a prefix needs no node of its own. A comparison is one condition:
    that it holds for every entry.
    """

    __hash__ = None

    _axiom_prefix = True

    def __init__(self, tape, stop, entry):
        self._tape, self._stop, self._entry = tape, stop, entry

    @property
    def _recorder(self):
        return self._stop._recorder

    def _with(self, args, combine):
        def at(arg, i):
            if not isinstance(arg, _Prefix):
                if symbolic(arg) and arg._var.sort not in NUMBERS:
                    raise TypeError("operands need the same length")
                return arg
            if arg._stop._var is not self._stop._var:
                raise TypeError("prefixes end at different indices")
            return arg._entry(i)

        return _Prefix(
            self._tape, self._stop, lambda i: combine(*(at(a, i) for a in args))
        )

    def _axiom_apply(self, name, args):
        from .. import ops

        return self._with(args, ops.get(name))

    @property
    def real(self):
        return self._with((self,), lambda a: a.real)

    @property
    def imag(self):
        return self._with((self,), lambda a: a.imag)

    def conj(self):
        return self._with((self,), lambda a: a.conj())

    conjugate = conj

    def _axiom_axes(self):
        raise ValueError("a Fourier transform needs a whole array, not x[:i]")

    def _axiom_sum(self):
        def add(i, s):
            entry = self._entry(i)
            row = symbolic(entry) and named(entry._var.sort)
            return s + (entry._axiom_sum() if row else entry)

        return fori_loop(0, self._stop, add, 0j if self._is_complex() else 0)

    def _is_complex(self) -> bool:
        tape = _Tape(self._recorder)
        token = _active.set(tape)
        try:
            entry = self._entry(_Proxy(tape, Var("i", self._stop._var.sort)))
            return symbolic(entry) and entry_of(entry._var.sort) is COMPLEX
        finally:
            tape.closed = True
            _active.reset(token)

    def _compare(self, other, combine):
        each = self._with((self, other), combine)

        def check(i, s):
            return s, each._entry(i)._axiom_quantify("all")

        tape = self._recorder
        return _loop(tape, tape.expression(self._stop), check, 0)[1]

    def __eq__(self, other):
        return self._compare(other, lambda a, b: a == b)

    def __lt__(self, other):
        return self._compare(other, lambda a, b: a < b)

    def __le__(self, other):
        return self._compare(other, lambda a, b: a <= b)

    def __gt__(self, other):
        return self._compare(other, lambda a, b: a > b)

    def __ge__(self, other):
        return self._compare(other, lambda a, b: a >= b)

    def __ne__(self, other):
        raise TypeError("prefixes compare with ==, <, <=, > and >=")

    def _axiom_length(self):
        # A loop index is a real number in arithmetic.
        tape = self._recorder
        return tape.record(Unary("real", tape.expression(self._stop)))

    def __add__(self, other):
        return self._with((self, other), lambda a, b: a + b)

    def __radd__(self, other):
        return self._with((other, self), lambda a, b: a + b)

    def __sub__(self, other):
        return self._with((self, other), lambda a, b: a - b)

    def __rsub__(self, other):
        return self._with((other, self), lambda a, b: a - b)

    def __mul__(self, other):
        return self._with((self, other), lambda a, b: a * b)

    def __rmul__(self, other):
        return self._with((other, self), lambda a, b: a * b)

    def __truediv__(self, other):
        return self._with((self, other), lambda a, b: a / b)

    def __rtruediv__(self, other):
        return self._with((other, self), lambda a, b: a / b)

    def __neg__(self):
        return self._with((self,), lambda a: -a)

    def __pow__(self, exponent):
        return self._with((self,), lambda a: a**exponent)

    def __matmul__(self, other):
        return (self * other)._axiom_sum()


def prefix(tape, vector, index: slice) -> _Prefix:
    """The entries of a vector before a loop's index."""
    if not tape.invariant:
        # JAX has no arrays whose length changes from one step to the next.
        raise TypeError("only a loop invariant can take the first i entries, x[:i]")
    stop = index.stop
    if (
        index.start is not None
        or index.step is not None
        or not isinstance(stop, _Proxy)
        or not isinstance(stop._var.sort, Below)
    ):
        raise TypeError("an invariant takes the first i entries as x[:i]")
    return _Prefix(tape, stop, lambda i: vector[i])


def read_invariant(fn, loop: Loop | While, inputs: tuple[Var, ...]) -> tuple:
    """Run fn(i, state, *inputs), a condition claimed before every step.

    Returns the index, the states and the condition. The index is n after the
    last step. A loop with a condition has no index: fn takes (state, *inputs).
    """
    return _statement(fn, loop, inputs, BOOL)


def read_measure(fn, loop: While, inputs: tuple[Var, ...]) -> tuple:
    """Run fn(state, *inputs), a real number that bounds the remaining steps."""
    _, states, value = _statement(fn, loop, inputs, REAL)
    return states, value


def _statement(fn, loop, inputs, sort):
    index = Var("i", loop.index.sort) if isinstance(loop, Loop) else None
    states = tuple(Var(s.name, s.sort) for s in loop.states)
    tape = _Tape()
    tape.invariant = True
    token = _active.set(tape)
    try:
        held = tuple(_Proxy(tape, s) for s in states)
        result = fn(
            *(() if index is None else (_Proxy(tape, index),)),
            held[0] if len(held) == 1 else held,
            *(_Proxy(tape, x) for x in inputs),
        )
        parts = tuple(result) if isinstance(result, (tuple, list)) else (result,)
        # A comparison of whole arrays holds at every entry.
        parts = tuple(
            p._axiom_quantify("all")
            if symbolic(p) and isinstance(p._var.sort, Mask)
            else p
            for p in parts
        )
        combined = parts[0]
        for part in parts[1:]:
            combined = combined & part
        body = tape.close(combined)
        if body.sort is not sort:
            raise TypeError(
                "an invariant is a condition"
                if sort is BOOL
                else "what decreases is a real number"
            )
    finally:
        tape.closed = True
        _active.reset(token)
    return index, states, body


def loop_hints(invariant=None, decreases=None) -> LoopHints:
    """The hints of a call. A single loop needs no tuple."""

    def each(given, read, what):
        if given is None:
            return ()
        found = tuple(given) if isinstance(given, (tuple, list)) else (given,)
        if not all(fn is None or callable(fn) for fn in found):
            raise TypeError(what)
        return tuple(None if fn is None else partial(read, fn) for fn in found)

    return LoopHints(
        each(
            invariant,
            read_invariant,
            "an invariant is a function of the index, state and inputs",
        ),
        each(
            decreases, read_measure, "decreases is a function of the state and inputs"
        ),
    )
