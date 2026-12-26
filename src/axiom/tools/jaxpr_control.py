"""Read the loops and branches of a jaxpr as those of the core language.

``scan`` over 0, 1, ... becomes a ``Loop``, ``while`` a ``While`` and ``cond`` a
``Cond``. A body is read as any other jaxpr, with variables for the states and the
index.
"""

from dataclasses import replace

from ..core import (
    BOOL,
    Below,
    Cond,
    Constant,
    Let,
    Loop,
    Tuple,
    Var,
    While,
    free_vars,
    substitute,
)
from .jaxpr_values import FLAGS, Index, Integers, Unsupported, Value, parameters


def _scan_parts(eqn, args):
    """The constants, the states and the arrays that the steps go through."""
    params = eqn.params
    if "ft_in" in params:
        # A tree of three groups, which JAX fills with the operands in the same way.
        groups = params["ft_in"].update(args).unpack()
        return *(list(group.vals) for group in groups), ("ft_in", "ft_out")
    first, states = params["num_consts"], params["num_carry"]
    # Whether the loop is linear, and how to differentiate it, is for JAX only.
    known = ("num_consts", "num_carry", "linear", "_split_transpose")
    present = tuple(name for name in known if name in params)
    after = first + states
    return args[:first], args[first:after], args[after:], present


def _opened(jaxpr):
    """A jaxpr and its constants. Newer versions of JAX store it without any."""
    return getattr(jaxpr, "jaxpr", jaxpr), getattr(jaxpr, "consts", ())


def _scope(reader, body, args):
    """The results of a body, and the bindings that belong inside it."""
    outside, reader.bindings = reader.bindings, []
    try:
        jaxpr, consts = _opened(body)
        return reader.run(jaxpr, consts, args), reader.bindings
    finally:
        reader.bindings = outside


def _with(bindings, expr):
    for var, value in reversed(bindings):
        expr = Let(var, value, expr)
    return expr


def _states(reader, values) -> tuple[list, list]:
    """The initial expressions, and the states as the body sees them."""
    init, inside = [], []
    for value in values:
        if not isinstance(value, Value) or value.dtype != reader.dtype:
            raise Unsupported("a loop whose state is not a real or an array of them")
        expr = reader.whole(value)
        axes = tuple(range(len(value.shape)))
        state = Var(f"s{len(init)}", expr.sort)
        init.append(expr)
        inside.append(Value(state, axes, value.shape, value.dtype))
    return init, inside


def _step(reader, values):
    """The next states, as one expression."""
    for value in values:
        if not isinstance(value, Value):
            raise Unsupported("a loop whose state is an integer")
    exprs = [reader.whole(value) for value in values]
    return exprs[0] if len(exprs) == 1 else Tuple(tuple(exprs))


def read_scan(reader, eqn, args) -> list[Value]:
    """A loop over 0, 1, ..., which stand for the positions along an axis."""
    import numpy as np

    constants, carry, arrays, others = _scan_parts(eqn, args)
    body, length, backwards, *_ = parameters(
        eqn, "jaxpr", "length", "reverse", "unroll", *others
    )
    if backwards or len(arrays) != 1 or len(constants) + len(carry) + 1 != len(args):
        raise Unsupported("scan in reverse, or over other than one array")
    (positions,) = arrays
    if (
        not isinstance(positions, Integers)
        or positions.shape != (length,)
        or not (positions.entries == np.arange(length)).all()
    ):
        raise Unsupported("scan over other than 0, 1, ...")
    constants = [reader.bind(value) for value in constants]
    carry = [reader.bind(value) for value in carry]
    names = [name for name, size in reader.sizes.items() if size == length]
    error = Unsupported(f"a loop of {length} steps, which is not the size of an axis")
    # Several axes can have this size. Any whose name fits the body is right, since
    # the program is only used at these sizes.
    for name in names:
        try:
            return _steps(reader, body, constants, carry, positions, name)
        except (Unsupported, TypeError) as failure:
            error = failure
    raise error


def _steps(reader, body, constants, carry, positions, name) -> list[Value]:
    (length,) = positions.shape
    var = Var("k", Below(name))
    init, states = _states(reader, carry)
    index = Index(var, length, (), positions.dtype)
    results, bindings = _scope(reader, body, [*constants, *states, index])
    after, outputs = results[: len(carry)], results[len(carry) :]
    step = _with(bindings, _step(reader, after)) if after else Tuple(())

    def loop(output, each):
        variables = tuple(state.expr for state in states)
        return Loop(
            var, variables, reader.length(name), tuple(init), step, output, each
        )

    if not results:
        # A value that nothing uses, defined where the operations of the body are.
        zeros = loop(_with(bindings, Constant(0)), True)
        reader.bind(Value(zeros, (0,), (length,), reader.dtype))
    found = [
        Value(loop(state.expr, False), state.axes, state.shape, state.dtype)
        for state in states
    ]
    for output in outputs:
        if not isinstance(output, Value) or output.dtype != reader.dtype:
            raise Unsupported("a loop that returns integers or conditions")
        expr = loop(_with(bindings, reader.whole(output)), True)
        shape = (length, *output.shape)
        found.append(Value(expr, tuple(range(len(shape))), shape, output.dtype))
    return found


def _inlined(bindings, expr):
    for var, value in reversed(bindings):
        expr = substitute(expr, {var: value})
    return expr


def _condition(variables, after, again, bindings):
    """The predicate that gives ``again`` at the next states ``after``."""
    if not isinstance(again, Value) or again.dtype != "bool":
        raise Unsupported("a loop whose last state is not a condition")
    # A next state that the condition uses has a name, since it is used twice.
    names = {}
    for variable, value in zip(variables, after, strict=True):
        if isinstance(value.expr, Var):
            names.setdefault(value.expr, variable)
    found = again.expr
    for var, value in reversed(bindings):
        if var not in names:
            found = substitute(found, {var: value})
    found = substitute(found, names)
    then = substitute(found, {v: a.expr for v, a in zip(variables, after, strict=True)})
    if _inlined(bindings, then) != _inlined(bindings, again.expr):
        raise Unsupported("a loop whose condition is not one of its states")
    return found


def read_while(reader, eqn, args) -> list[Value]:
    """A loop that carries its condition: the last state says whether to go on.

    The core language has the condition as a predicate of the other states. It is
    found in the body, where the last result is the predicate of the next states. To
    be right it must also give the condition that the loop starts with.
    """
    test, body, test_constants, constants = parameters(
        eqn, "cond_jaxpr", "body_jaxpr", "cond_nconsts", "body_nconsts"
    )
    asked, test_values = _opened(test)
    if test_constants or test_values or asked.eqns or len(args) < constants + 2:
        raise Unsupported("a loop whose condition is not its last state")
    if len(asked.outvars) != 1 or asked.outvars[0] is not asked.invars[-1]:
        raise Unsupported("a loop whose condition is not its last state")
    # The condition at the start may use these values, so they need names.
    args = [reader.bind(value) for value in args]
    *carry, running = args[constants:]
    if not isinstance(running, Value) or running.dtype != "bool":
        raise Unsupported("a loop whose last state is not a condition")
    init, states = _states(reader, carry)
    flag = Value(Var("running", running.expr.sort), (), (), "bool")
    (*after, again), bindings = _scope(reader, body, [*args[:constants], *states, flag])
    step = _step(reader, after)
    # Each next state as the whole array, which its variable stands for.
    after = [
        replace(value, expr=reader.whole(value), axes=tuple(range(len(value.shape))))
        for value in after
    ]
    variables = [state.expr for state in states]
    condition = _condition(variables, after, again, bindings)
    # What JAX computes must be this predicate, of the first and of the next states.
    first = substitute(condition, dict(zip(variables, init, strict=True)))
    start = _inlined(reader.bindings, first)
    if start != _inlined(reader.bindings, running.expr):
        raise Unsupported("a loop that starts with another condition")
    step = _with(bindings, step)
    if flag.expr in free_vars(step):
        raise Unsupported("a loop whose step uses its condition")
    return [
        *(
            replace(
                state,
                expr=While(tuple(variables), condition, tuple(init), step, state.expr),
            )
            for state in states
        ),
        # Where the loop has stopped its condition is false.
        Value(Constant(False, BOOL), (), (), "bool"),
    ]


def read_cond(reader, eqn, args) -> list[Value]:
    """Two branches, of which only the selected one is evaluated.

    The operands are evaluated before that, and every operation of a branch stays
    inside it.
    """
    (branches,) = parameters(eqn, "branches")
    which, *operands = args
    if len(branches) != 2 or not isinstance(which, Value) or which.shape:
        raise Unsupported("a branch selected by other than one condition")
    if which.dtype not in FLAGS:
        raise Unsupported(f"a branch selected by {which.dtype}")
    condition = reader.bind(which).expr
    operands = [reader.bind(value) for value in operands]
    # In the order of the values they belong to: 0, 1.
    (no, no_bindings), (yes, yes_bindings) = (
        _scope(reader, branch, operands) for branch in branches
    )

    def choice(then, orelse):
        return Cond(condition, _with(yes_bindings, then), _with(no_bindings, orelse))

    if not eqn.outvars:
        # A value that nothing uses, defined where the selected branch is.
        nothing = choice(Constant(0), Constant(0))
        reader.bind(Value(nothing, (), (), reader.dtype))
    found = []
    for a, b in zip(yes, no, strict=True):
        if not all(isinstance(v, Value) for v in (a, b)) or a.dtype != b.dtype:
            raise Unsupported("a branch that returns integers")
        if a.dtype not in ("bool", reader.dtype):
            raise Unsupported(f"a branch that returns {a.dtype}")
        axes, exprs = a.axes, (a.expr, b.expr)
        if a.axes != b.axes:
            axes, exprs = tuple(range(len(a.shape))), (reader.whole(a), reader.whole(b))
        found.append(Value(choice(*exprs), axes, a.shape, a.dtype))
    return found
