"""Optional JAX execution of an already captured scalar or vector program."""

import operator

from ..numerical import NumericalProgram

_OPERATORS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "neg": operator.neg,
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "le": operator.le,
    "and": operator.and_,
    "or": operator.or_,
    "not": operator.invert,
    "implies": lambda a, b: ~a | b,
}


def build(program: NumericalProgram, *, jit: bool = True):
    """Return a callable on typed arrays producing (valid, value)."""
    try:
        import jax
        import jax.numpy as jnp
    except ModuleNotFoundError as exc:
        if exc.name != "jax":
            raise
        raise ImportError("JAX execution requires the 'jax' extra") from exc

    if not isinstance(program, NumericalProgram):
        raise TypeError("lower a mathematical program before building a kernel")
    dtype = jnp.dtype(program.policy.dtype)
    arity = len(program.source.inputs)

    def check_precision():
        if dtype == jnp.float64 and not jax.config.x64_enabled:
            raise ValueError("float64 requires JAX_ENABLE_X64=1")

    check_precision()
    bits, shift = (jnp.uint32, 23) if dtype == jnp.float32 else (jnp.uint64, 52)

    def normal_or_zero(value):
        # Some devices flush subnormals for comparisons. Inspect stored bits.
        magnitude = jax.lax.bitcast_convert_type(jnp.abs(value), bits)
        return jnp.isfinite(value) & ((magnitude == 0) | (magnitude >= 1 << shift))

    def kernel(*args):
        slots = list(args)
        valid = jnp.asarray(True)
        for arg in args:
            valid = valid & jnp.all(normal_or_zero(arg))
        for step in program.instructions:
            operands = tuple(slots[i] for i in step.args)
            op = step.op
            if op == "literal":
                kind = jnp.bool_ if type(step.literal) is bool else dtype
                value = jnp.asarray(step.literal, dtype=kind)
            elif op == "sum":
                value = jnp.sum(operands[0])
            elif op == "require":
                condition, value = operands
                valid = valid & condition
            elif op == "div":
                a, b = operands
                valid = valid & (b != 0)
                value = a / jnp.where(b != 0, b, jnp.ones_like(b))
                valid = valid & ((a == 0) | (value != 0))
            elif op == "pow":
                (base,) = operands
                value = base**step.literal
                valid = valid & ((base == 0) | (value != 0))
            else:
                value = _OPERATORS[op](*operands)
                if op == "eq":
                    value = jnp.all(value)
                elif op == "ne":
                    value = jnp.any(value)
                elif op in ("add", "sub"):
                    a, b = operands
                    cancels = a == (-b if op == "add" else b)
                    valid = valid & jnp.all(cancels | (value != 0))
                elif op == "mul":
                    a, b = operands
                    valid = valid & jnp.all((a == 0) | (b == 0) | (value != 0))
            if value.dtype != jnp.bool_:
                valid = valid & jnp.all(normal_or_zero(value))
            slots.append(value)
        return valid, slots[program.output]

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
