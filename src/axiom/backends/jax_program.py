"""JAX execution of numerical programs, with an optional validity flag.

Unchecked execution performs exactly the program's operations. Checked
execution also returns whether every represented value at an instruction
boundary was finite and normal or zero, no divisor was zero, no requirement
failed and no product, sum, quotient or power was flushed to zero when its
operands rule out an exact zero.
"""

import operator

from .. import ops
from ..core import ONE, DirectSum
from ..numerical import NumericalProgram

_OPERATORS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "matmul": operator.matmul,
    "neg": operator.neg,
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
    "and": operator.and_,
    "or": operator.or_,
    "not": operator.invert,
    "implies": lambda a, b: ~a | b,
    "each_eq": operator.eq,
    "each_ne": operator.ne,
    "each_lt": operator.lt,
    "each_le": operator.le,
    "each_and": operator.and_,
    "each_or": operator.or_,
}


def _jax():
    try:
        import jax
        import jax.numpy as jnp
    except ModuleNotFoundError as exc:
        if exc.name not in ("jax", "jaxlib"):
            raise
        raise ImportError("JAX execution requires the 'jax' extra") from exc
    return jax, jnp


def precision(dtype):
    """Validate a requested dtype. ``None`` follows the inputs."""
    jax, jnp = _jax()
    if dtype is None:
        return None
    dtype = jnp.dtype(dtype)
    if dtype not in (jnp.float32, jnp.float64):
        raise TypeError("expected float32 or float64")
    if dtype == jnp.float64 and not jax.config.x64_enabled:
        raise ValueError(
            "float64 requested with JAX x64 disabled. Set JAX_ENABLE_X64=1 before starting Python"
        )
    return dtype


def arrays(inputs, dtype):
    """Convert real inputs to one floating dtype, by default the inputs' own."""
    _, jnp = _jax()
    args = tuple(map(jnp.asarray, inputs))
    if any(a.dtype.kind not in "iuf" for a in args):
        raise TypeError("expected real inputs")
    effective = precision(dtype) or jnp.result_type(*args, 1.0)
    return tuple(jnp.asarray(a, dtype=effective) for a in args)


def dimensions(symbols, args):
    """Infer the size of every named space from operator input matrices."""
    dims = {ONE: 1}
    sums = []
    for var, arg in zip(symbols, args, strict=True):
        if arg.ndim != 2:
            raise ValueError(
                "operators require matrices, including (n, 1) column vectors"
            )
        for space, size in zip((var.codomain, var.domain), arg.shape, strict=True):
            if isinstance(space, DirectSum):
                sums.append((space, size))
            elif dims.setdefault(space, size) != size:
                raise ValueError(f"inconsistent dimension for {space.name}")

    def size_of(space):
        if isinstance(space, DirectSum):
            return size_of(space.left) + size_of(space.right)
        if space not in dims:
            raise ValueError(f"cannot infer dimension for {space.name}")
        return dims[space]

    for space, size in sums:
        if size_of(space) != size:
            raise ValueError("inconsistent direct sum dimension")
    return dims, size_of


def run(program: NumericalProgram, args, *, check: bool):
    """Execute the instructions on JAX arrays. Traceable under ``jax.jit``."""
    jax, jnp = _jax()
    dtype = jnp.dtype(program.policy.dtype)
    bits, shift = (jnp.uint32, 23) if dtype == jnp.float32 else (jnp.uint64, 52)

    def normal_or_zero(value):
        # Some devices flush subnormals for comparisons. Inspect stored bits.
        magnitude = jax.lax.bitcast_convert_type(jnp.abs(value), bits)
        return jnp.isfinite(value) & ((magnitude == 0) | (magnitude >= 1 << shift))

    # Unchecked execution carries no flag: an empty tuple adds nothing to the
    # compiled program, inside loops and branches too.
    def flag(value):
        return jnp.asarray(value) if check else ()

    def both(valid, good):
        return valid & good if check else ()

    def loop(step, operands, before):
        """Validity, the final states and, if computed, a value per step."""
        block, length = step.literal
        stop, *init = operands

        def advance(k, carry):
            valid, states = carry
            good, results = execute(block, before, (k, *states))
            return (both(valid, good), results[: len(init)]), results[len(init) :]

        start = (flag(True), tuple(init))
        if length is None:
            # To the index of an enclosing loop, known only as it runs.
            valid, states = jax.lax.fori_loop(
                0, stop, lambda k, carry: advance(k, carry)[0], start
            )
            return valid, states
        if length == 0:
            # JAX would still trace a step, which reads an entry.
            each = [jnp.zeros(0, dtype)] * (len(block.output) - len(init))
            return flag(True), (*init, *each)
        (valid, states), each = jax.lax.scan(
            lambda carry, k: advance(k, carry), start, jnp.arange(length)
        )
        return valid, (*states, *each)

    def repeated(step, init, before):
        """Validity and the states where the condition first fails."""
        condition, advance = step.literal

        def test(valid, states):
            good, (running,) = execute(condition, before, states)
            valid = both(valid, good)
            # With invalid values the condition might hold forever.
            return valid, states, running & valid if check else running

        def body(carry):
            valid, states, _ = carry
            good, states = execute(advance, before, states)
            return test(both(valid, good), states)

        start = test(flag(True), tuple(init))
        valid, states, _ = jax.lax.while_loop(lambda carry: carry[2], body, start)
        return valid, states

    def execute(block, before, arguments=()):
        """Run instructions after these slots, giving (valid, output)."""
        slots = list(before)
        valid = flag(True)
        for step in block.instructions:
            operands = tuple(slots[i] for i in step.args)
            op = step.op
            if op == "literal":
                kind = jnp.bool_ if type(step.literal) is bool else dtype
                value = jnp.asarray(step.literal, dtype=kind)
            elif op == "cond":
                # JAX runs the selected branch only, and its flag alone counts.
                then, orelse = step.literal
                chosen, value = jax.lax.cond(
                    operands[0],
                    lambda before=tuple(slots), block=then: execute(block, before),
                    lambda before=tuple(slots), block=orelse: execute(block, before),
                )
                valid = both(valid, chosen)
            elif op == "loop":
                good, value = loop(step, operands, tuple(slots))
                valid = both(valid, good)
                # Its values were checked as they were computed.
                slots.append(value)
                continue
            elif op == "map":
                body, shape = step.literal
                if shape[0] == 0:
                    # JAX would still trace a step, which reads an entry.
                    value = jnp.zeros(shape, dtype)
                else:
                    good, (value,) = jax.vmap(
                        lambda k, before=tuple(slots), body=body: execute(
                            body, before, (k,)
                        )
                    )(jnp.arange(shape[0]))
                    if check:
                        valid = valid & jnp.all(good)
                slots.append(value)
                continue
            elif op == "while":
                good, value = repeated(step, operands, tuple(slots))
                valid = both(valid, good)
                slots.append(value)
                continue
            elif op == "argument":
                slots.append(arguments[step.literal])
                continue
            elif op == "item":
                value = operands[0][step.literal]
            elif op == "at":
                value = operands[0][operands[1]]
            elif op == "put_at":
                array, k, new = operands
                value = array.at[k].set(new)
            elif op == "full":
                value = jnp.full(step.literal, operands[0], dtype=dtype)
            elif op == "real":
                value = jnp.asarray(operands[0], dtype=dtype)
            elif op == "sum":
                value = jnp.sum(operands[0])
            elif op in ("get", "put"):
                array, *new = operands
                k = step.literal
                if not -array.shape[0] <= k < array.shape[0]:
                    if not check:
                        raise ValueError(f"index {k} is out of range")
                    # JAX reads another entry or refuses; the flag reports it.
                    valid = jnp.asarray(False)
                    value = array if new else jnp.zeros(array.shape[1:], dtype=dtype)
                else:
                    value = array.at[k].set(new[0]) if new else array[k]
            elif op == "reduce":
                (array,) = operands
                kind, axis, running = step.literal
                if kind in ("max", "min") and 0 in (
                    array.shape if axis is None else (array.shape[axis],)
                ):
                    if not check:
                        raise ValueError(f"{kind} of no entries is undefined")
                    # JAX refuses this; the flag reports it instead.
                    valid = jnp.asarray(False)
                    left = (
                        array.shape[:axis] + array.shape[axis + 1 :]
                        if axis is not None
                        else ()
                    )
                    value = jnp.zeros(left, dtype=dtype)
                else:
                    name = f"cum{kind}" if running else kind
                    value = getattr(jnp, name)(array, axis=axis)
                    if check and kind == "prod":
                        zero = getattr(jnp, "cumsum" if running else "sum")(
                            array == 0, axis=axis
                        )
                        valid = valid & jnp.all((zero > 0) | (value != 0))
            elif op in ("all", "any"):
                value = getattr(jnp, op)(operands[0])
            elif op == "require":
                condition, value = operands
                valid = both(valid, condition)
            elif op == "div":
                a, b = operands
                if check:
                    nonzero = b != 0
                    valid = valid & jnp.all(nonzero)
                    value = a / jnp.where(nonzero, b, jnp.ones_like(b))
                    valid = valid & jnp.all((a == 0) | (value != 0))
                else:
                    value = a / b
            elif op == "pow":
                (base,) = operands
                value = base**step.literal
                if check:
                    valid = valid & jnp.all((base == 0) | (value != 0))
            elif op == "index":
                value = operands[0][step.literal]
            elif op == "rearrange":
                positions, shape = step.literal
                flat = jnp.concatenate([jnp.ravel(a) for a in operands])
                value = flat[jnp.asarray(positions)].reshape(shape)
            elif op == "transpose":
                value = operands[0].T
            elif op == "entry":
                value = operands[0][0, 0]
            elif op == "eye":
                value = jnp.eye(step.literal, dtype=dtype)
            elif op == "zeros":
                value = jnp.zeros(step.literal, dtype=dtype)
            elif op == "inv":
                value = jnp.linalg.inv(operands[0])
            elif op == "solve":
                value = jnp.linalg.solve(*operands)
            elif op == "columns":
                value = jnp.concatenate(operands, axis=1)
            elif op == "diagonal":
                value = jnp.diag(operands[0][:, 0])
            elif op == "scale_rows":
                value = operands[0] * operands[1]
            elif op == "scale":
                value = operands[0][0, 0] * operands[1]
            elif op == "number":
                value = jnp.full((1, 1), step.literal, dtype=dtype)
            elif op == "scale_cols":
                value = operands[0] * operands[1].T
            elif ops.get(op) is not None:
                function = ops.get(op)
                value = ops.jax_function(function.jax)(*operands)
                if check and function.valid is not None:
                    valid = valid & jnp.all(function.valid(jnp, *operands))
            else:
                value = _OPERATORS[op](*operands)
                if op == "eq":
                    value = jnp.all(value)
                elif op == "ne":
                    value = jnp.any(value)
                elif check and op in ("add", "sub"):
                    a, b = operands
                    cancels = a == (-b if op == "add" else b)
                    valid = valid & jnp.all(cancels | (value != 0))
                elif check and op == "mul":
                    a, b = operands
                    valid = valid & jnp.all((a == 0) | (b == 0) | (value != 0))
            if check and value.dtype != jnp.bool_:
                valid = valid & jnp.all(normal_or_zero(value))
            slots.append(value)
        if isinstance(block.output, tuple):
            return valid, tuple(slots[k] for k in block.output)
        return valid, slots[block.output]

    valid, result = execute(program, args)
    if not check:
        return result
    for arg in args:
        valid = valid & jnp.all(normal_or_zero(arg))
    return valid, result


def build(program: NumericalProgram, *, jit: bool = True):
    """Return a callable on typed arrays producing (valid, value)."""
    jax, jnp = _jax()
    if not isinstance(program, NumericalProgram):
        raise TypeError("lower a mathematical program before building a kernel")
    dtype = jnp.dtype(program.policy.dtype)
    arity = len(program.source.inputs)

    def check_precision():
        if dtype == jnp.float64 and not jax.config.x64_enabled:
            raise ValueError("float64 requires JAX_ENABLE_X64=1")

    check_precision()

    def kernel(*args):
        return run(program, args, check=True)

    execute = kernel
    if jit:
        signature = tuple(
            jax.ShapeDtypeStruct(shape, dtype) for shape in program.shapes
        )
        execute = jax.jit(kernel).lower(*signature).compile()

    def checked(*args):
        check_precision()
        if len(args) != arity:
            raise TypeError(f"expected {arity} arguments")
        for arg, shape in zip(args, program.shapes, strict=True):
            if (
                getattr(arg, "shape", None) != shape
                or getattr(arg, "dtype", None) != dtype
            ):
                raise TypeError(f"expected shape {shape} and dtype {dtype}")
        return execute(*(jnp.asarray(arg) for arg in args))

    return checked


def _policy(args):
    from ..numerical import ScalarPolicy

    return ScalarPolicy(str(args[0].dtype) if args else "float32")


def array_executor(root, programs, shapes, dtype, *, check=False):
    """Run a source-backed implementation, lowering once per traced shape."""
    from ..numerical import lower

    _, jnp = _jax()
    program = programs[root, False]

    def execute(*inputs):
        args = arrays(inputs, dtype)
        lengths = {}
        for arg, shape in zip(args, shapes, strict=True):
            dims = shape.dims
            if arg.ndim == len(dims):
                dims = tuple(
                    lengths.setdefault(d, k) if isinstance(d, str) else d
                    for d, k in zip(dims, arg.shape, strict=True)
                )
            if arg.shape != dims:
                raise ValueError(f"input shape {arg.shape} does not match {dims}")
        n = lengths.pop("n", None)
        plan = lower(program, _policy(args), n=n, programs=programs, lengths=lengths)
        result = run(plan, args, check=check)
        if check:
            valid, value = result
            return valid, jnp.asarray(value, dtype=args[0].dtype)
        return jnp.asarray(result, dtype=args[0].dtype)

    return execute


def operator_executor(symbols, output, dtype, *, check=False):
    """Run an operator expression with space sizes taken from the inputs."""
    from ..numerical import lower, operator_program

    source = operator_program(symbols, output)

    def execute(*inputs):
        args = arrays(inputs, dtype)
        sizes, _ = dimensions(symbols, args)
        return run(lower(source, _policy(args), sizes=sizes), args, check=check)

    return execute
