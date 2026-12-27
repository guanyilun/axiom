"""JAX execution of numerical programs, with an optional validity flag.

Unchecked execution performs exactly the program's operations. Checked
execution also returns whether every represented value at an instruction
boundary was finite and normal or zero, no divisor was zero, no requirement
failed and no product, sum, quotient or power was flushed to zero when its
operands rule out an exact zero. For products, quotients and powers of complex
numbers this holds for each part.
"""

import operator

from .. import ops
from ..core import COMPLEX, ONE, REAL, DirectSum, entry_of, size_parts, size_value
from ..numerical import NumericalProgram
from ..ops import fourier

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


def _real(dtype):
    """The dtype of the parts of complex numbers; a real dtype is its own."""
    _, jnp = _jax()
    return jnp.finfo(dtype).dtype if jnp.dtype(dtype).kind == "c" else dtype


def _entry_dtype(dtype, entry):
    """The dtype of real or complex entries in this precision."""
    _, jnp = _jax()
    return jnp.result_type(dtype, jnp.complex64) if entry is COMPLEX else dtype


def arrays(inputs, dtype, entries=()):
    """Convert inputs to one precision, by default the inputs' own.

    ``entries`` says which inputs are complex; without it all are real. Functions
    in place of matrices stay as they are.
    """
    _, jnp = _jax()
    args = tuple(a if callable(a) else jnp.asarray(a) for a in inputs)
    entries = entries or (None,) * len(args)
    given = [(a, e) for a, e in zip(args, entries, strict=True) if not callable(a)]
    if any(a.dtype.kind not in ("iufc" if e is COMPLEX else "iuf") for a, e in given):
        raise TypeError("expected real inputs, or complex ones where declared")
    effective = precision(dtype) or jnp.result_type(
        *(_real(a.dtype) for a, _ in given), 1.0
    )
    return tuple(
        a if callable(a) else jnp.asarray(a, dtype=_entry_dtype(effective, e))
        for a, e in zip(args, entries, strict=True)
    )


def passed(args):
    """Let functions in place of matrices pass through ``jax.jit``.

    JAX compiles again for another function. A ``jax.tree_util.Partial`` can hold
    arrays that change without that.
    """
    jax, _ = _jax()
    partial = jax.tree_util.Partial
    return tuple(
        partial(a) if callable(a) and not isinstance(a, partial) else a for a in args
    )


class MatrixFunction:
    """A matrix that is only known by a function computing its products."""

    ndim = 2

    def __init__(self, function, shape, dtype, transposed=None):
        self.function, self.shape, self.dtype = function, shape, dtype
        self.transposed = transposed

    def complex(self, dtype):
        """The same real matrix, for products with complex arrays."""

        def product(x):
            _, jnp = _jax()
            return jnp.asarray(
                self.product(x.real) + 1j * self.product(x.imag), dtype=dtype
            )

        return _ComplexMatrixFunction(product, self.shape, dtype, self)

    @property
    def T(self):
        if self.transposed is not None:
            return self.transposed
        jax, _ = _jax()
        rows, cols = self.shape
        taken = jax.ShapeDtypeStruct((cols,), self.dtype)

        def back(y):
            try:
                return jax.linear_transpose(self.product, taken)(y)[0]
            except Exception as exc:
                raise TypeError(
                    "the program multiplies by the transpose, which JAX cannot derive"
                    " from this function: it is not linear, or runs code outside JAX"
                ) from exc

        return MatrixFunction(back, (cols, rows), self.dtype, self)

    def product(self, x):
        _, jnp = _jax()
        return jnp.asarray(self.function(x), dtype=self.dtype)

    def __matmul__(self, other):
        jax, _ = _jax()
        if isinstance(other, MatrixFunction):
            return MatrixFunction(
                lambda x: self.product(other.product(x)),
                (self.shape[0], other.shape[1]),
                self.dtype,
            )
        if other.ndim == 1:
            return self.product(other)
        if other.shape[1] == 1:
            return self.product(other[:, 0])[:, None]
        return jax.vmap(self.product, 1, 1)(other)

    def __rmatmul__(self, other):
        return self.T @ other if other.ndim == 1 else (self.T @ other.T).T


def matrix_functions(args, axes, size, learn, dtype):
    """Give functions among the arguments the shape of the matrix they replace.

    ``axes`` names both axes of each argument. ``size`` looks up a name, giving None
    if no array has shown its size yet, and ``learn`` records one.
    """
    jax, _ = _jax()
    args = list(args)
    waiting = [k for k, a in enumerate(args) if callable(a)]
    for k in waiting:
        if len(axes[k]) != 2:
            raise TypeError("only a matrix can be replaced by a function")
    while waiting:
        ready = [k for k in waiting if size(axes[k][1]) is not None]
        if not ready or dtype is None:
            raise ValueError(
                "no array shows the size of the vectors that a function takes"
            )
        for k in ready:
            row, col = axes[k]
            taken = jax.ShapeDtypeStruct((size(col),), dtype)
            found = jax.eval_shape(args[k], taken)
            shape = getattr(found, "shape", None)
            if shape is None or len(shape) != 1 or found.dtype.kind not in "iuf":
                raise TypeError(
                    "a function in place of a matrix returns one real vector,"
                    f" not {found}"
                )
            if size(row) is None:
                learn(row, shape[0])
            elif shape[0] != size(row):
                raise ValueError(
                    f"the function returns {shape[0]} entries, not {size(row)}"
                )
            args[k] = MatrixFunction(args[k], (shape[0], size(col)), dtype)
            waiting.remove(k)
    return tuple(args)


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


class _ComplexMatrixFunction(MatrixFunction):
    """A real matrix that is only known by a function, in complex products."""

    def __init__(self, function, shape, dtype, real):
        super().__init__(function, shape, dtype)
        self.real = real

    @property
    def T(self):
        return self.real.T.complex(self.dtype)


def _lost(part, first, second):
    """Where this part of a complex result is zero although the exact one is not.

    The exact one is the sum of two products, up to a positive factor. It is zero
    if both are, or if they cancel.
    """
    none = [(a == 0) | (b == 0) for a, b in (first, second)]
    p, q = (a * b for a, b in (first, second))
    return (part == 0) & ~(none[0] & none[1]) & ~((p == -q) & (p != 0))


def _keeps_product(a, b, value):
    """Whether no part of a complex product was flushed to zero."""
    lost = _lost(value.real, (a.real, b.real), (a.imag, -b.imag))
    return ~(lost | _lost(value.imag, (a.real, b.imag), (a.imag, b.real)))


def _keeps_quotient(jnp, a, b, value):
    """Whether no part of a complex quotient was flushed to zero."""
    size = jnp.maximum(jnp.abs(b.real), jnp.abs(b.imag))
    size = jnp.where(size == 0, jnp.ones_like(size), size)
    re, im = b.real / size, b.imag / size
    # A part of b too small for this scale is not zero.
    small = ((re == 0) & (b.real != 0)) | ((im == 0) & (b.imag != 0))
    lost = _lost(value.real, (a.real, re), (a.imag, im))
    lost = lost | _lost(value.imag, (a.imag, re), (a.real, -im))
    return ~(lost | small & ((value.real == 0) | (value.imag == 0)))


def run(program: NumericalProgram, args, *, check: bool):
    """Execute the instructions on JAX arrays. Traceable under ``jax.jit``."""
    jax, jnp = _jax()
    dtype = jnp.dtype(program.policy.dtype)
    bits, shift = (jnp.uint32, 23) if dtype == jnp.float32 else (jnp.uint64, 52)

    def normal_or_zero(value):
        # Some devices flush subnormals for comparisons. Inspect stored bits.
        if value.dtype.kind == "c":
            return normal_or_zero(value.real) & normal_or_zero(value.imag)
        magnitude = jax.lax.bitcast_convert_type(jnp.abs(value), bits)
        return jnp.isfinite(value) & ((magnitude == 0) | (magnitude >= 1 << shift))

    # Unchecked execution carries no flag: an empty tuple adds nothing to the
    # compiled program, inside loops and branches too.
    def flag(value):
        return jnp.asarray(value) if check else ()

    def both(valid, good):
        return valid & good if check else ()

    def loop(step, operands, before, valid):
        """Validity, the final states and, if computed, a value per step."""
        block, length, output = step.literal
        stop, *init = operands

        def advance(k, carry):
            valid, states = carry
            valid, results = execute(block, before, (k, *states), valid)
            return (valid, results[: len(init)]), results[len(init) :]

        start = (valid, tuple(init))
        if length is None:
            # To the index of an enclosing loop, known only as it runs.
            valid, states = jax.lax.fori_loop(
                0, stop, lambda k, carry: advance(k, carry)[0], start
            )
            return valid, states
        if length == 0:
            # JAX would still trace a step, which reads an entry.
            each = [jnp.zeros(0, _entry_dtype(dtype, entry_of(output)))] * (
                len(block.output) - len(init)
            )
            return valid, (*init, *each)
        (valid, states), each = jax.lax.scan(
            lambda carry, k: advance(k, carry), start, jnp.arange(length)
        )
        return valid, (*states, *each)

    def repeated(step, init, before, valid):
        """Validity and the states where the condition first fails."""
        condition, advance = step.literal

        def test(valid, states):
            valid, (running,) = execute(condition, before, states, valid)
            # With invalid values the condition might hold forever.
            return valid, states, running & valid if check else running

        def body(carry):
            valid, states, _ = carry
            return test(*execute(advance, before, states, valid))

        start = test(valid, tuple(init))
        valid, states, _ = jax.lax.while_loop(lambda carry: carry[2], body, start)
        return valid, states

    def execute(block, before, arguments, valid):
        """Run instructions after these slots, giving (valid, output).

        A loop must know of earlier invalid values, which might keep it running.
        """
        slots = list(before)
        for step in block.instructions:
            operands = tuple(slots[i] for i in step.args)
            op = step.op
            if op == "complex" and isinstance(operands[0], MatrixFunction):
                slots.append(operands[0].complex(_entry_dtype(dtype, COMPLEX)))
                continue
            if any(isinstance(a, MatrixFunction) for a in operands):
                if op not in ("matmul", "transpose"):
                    raise TypeError(
                        "a function can replace a matrix only in products, and this"
                        f" program also uses it in {op!r}"
                    )
                value = (
                    operands[0].T if op == "transpose" else operator.matmul(*operands)
                )
                if isinstance(value, MatrixFunction):
                    slots.append(value)
                    continue
                # An array: checked below like any other.
            elif op == "literal":
                kind = jnp.bool_ if type(step.literal) is bool else dtype
                if type(step.literal) is complex:
                    kind = _entry_dtype(dtype, COMPLEX)
                value = jnp.asarray(step.literal, dtype=kind)
            elif op == "cond":
                # JAX runs the selected branch only, and its flag alone counts.
                then, orelse = step.literal
                outside = tuple(slots), (), valid
                valid, value = jax.lax.cond(
                    operands[0],
                    lambda block=then, outside=outside: execute(block, *outside),
                    lambda block=orelse, outside=outside: execute(block, *outside),
                )
            elif op == "loop":
                valid, value = loop(step, operands, tuple(slots), valid)
                # Its values were checked as they were computed.
                slots.append(value)
                continue
            elif op == "map":
                body, shape, entry = step.literal
                if shape[0] == 0:
                    # JAX would still trace a step, which reads an entry.
                    kind = _entry_dtype(dtype, entry) if entry else bool
                    value = jnp.zeros(shape, kind)
                else:
                    good, (value,) = jax.vmap(
                        lambda k, before=tuple(slots), body=body, valid=valid: execute(
                            body, before, (k,), valid
                        )
                    )(jnp.arange(shape[0]))
                    if check:
                        valid = jnp.all(good)
                slots.append(value)
                continue
            elif op == "while":
                valid, value = repeated(step, operands, tuple(slots), valid)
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
                value = jnp.full(step.literal, operands[0])
            elif op == "real":
                value = jnp.asarray(operands[0], dtype=dtype)
            elif op == "complex":
                value = jnp.asarray(operands[0], dtype=_entry_dtype(dtype, COMPLEX))
            elif op == "conj":
                value = jnp.conj(operands[0])
            elif op == "real_part":
                value = jnp.real(operands[0])
            elif op == "imag_part":
                value = jnp.imag(operands[0])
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
                    value = array if new else jnp.zeros(array.shape[1:], array.dtype)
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
                        if value.dtype.kind == "c":
                            each = array if axis is not None else jnp.ravel(array)
                            each = jnp.moveaxis(each, axis or 0, 0)
                            sofar = jnp.cumprod(each, axis=0)
                            kept = _keeps_product(sofar[:-1], each[1:], sofar[1:])
                            valid = valid & jnp.all(kept)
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
                    if value.dtype.kind == "c":
                        valid = valid & jnp.all(_keeps_quotient(jnp, a, b, value))
                else:
                    value = a / b
            elif op == "pow":
                (base,) = operands
                value = base**step.literal
                if check:
                    valid = valid & jnp.all((base == 0) | (value != 0))
                    if value.dtype.kind == "c" and step.literal > 1:
                        before = base ** (step.literal - 1)
                        kept = _keeps_product(before, base, value)
                        valid = valid & jnp.all(kept)
            elif op == "index":
                value = operands[0][step.literal]
            elif op == "rearrange":
                positions, shape = step.literal
                flat = jnp.concatenate([jnp.ravel(a) for a in operands])
                value = flat[jnp.asarray(positions)].reshape(shape)
            elif op == "transpose":
                value = operands[0].T
            elif op == "fourier":
                value = fourier.transform(operands[0], *step.literal, jnp)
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
                    if value.dtype.kind == "c":
                        valid = valid & jnp.all(_keeps_product(a, b, value))
            if check and value.dtype != jnp.bool_:
                valid = valid & jnp.all(normal_or_zero(value))
            slots.append(value)
        many = isinstance(block.output, tuple)
        found = tuple(slots[k] for k in (block.output if many else (block.output,)))
        if any(isinstance(x, MatrixFunction) for x in found):
            raise TypeError(
                "the program returns a matrix that is only known by a function"
            )
        return valid, found if many else found[0]

    valid = flag(True)
    for arg in args:
        if check and not isinstance(arg, MatrixFunction):
            valid = valid & jnp.all(normal_or_zero(arg))
    valid, result = execute(program, args, (), valid)
    return (valid, result) if check else result


def build(program: NumericalProgram, *, jit: bool = True):
    """Return a callable on typed arrays producing (valid, value)."""
    jax, jnp = _jax()
    if not isinstance(program, NumericalProgram):
        raise TypeError("lower a mathematical program before building a kernel")
    dtype = jnp.dtype(program.policy.dtype)
    sorts = [x.sort for x in program.source.inputs]
    if any(COMPLEX in (entry_of(s), getattr(s, "entry", None)) for s in sorts):
        raise TypeError("expected real inputs")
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


def _dtype(args):
    """The precision of the arrays, as a real dtype."""
    return next((_real(a.dtype) for a in args if not callable(a)), None)


def _policy(dtype):
    from ..numerical import ScalarPolicy

    return ScalarPolicy(str(dtype) if dtype is not None else "float32")


def array_executor(root, programs, shapes, dtype, *, check=False):
    """Run a source-backed implementation, lowering once per traced shape."""
    from ..numerical import lower

    _, jnp = _jax()
    program = programs[root, False]

    def execute(*inputs):
        entries = tuple(COMPLEX if shape.complex else REAL for shape in shapes)
        args = arrays(inputs, dtype, entries)
        if any(
            callable(a) and e is COMPLEX for a, e in zip(args, entries, strict=True)
        ):
            raise TypeError("a function can replace a real matrix only")
        lengths = {}
        derived = {}
        kind = _dtype(args)

        def learn(size, found):
            """The size of an axis, which must agree with the others."""
            sizes = lengths if size.isidentifier() else derived
            return sizes.setdefault(size, found)

        def known(size):
            found = size_value(size, lengths)
            return derived.get(size) if found is None else found

        for arg, shape in zip(args, shapes, strict=True):
            if callable(arg):
                continue
            dims = shape.dims
            if arg.ndim == len(dims):
                dims = tuple(
                    learn(d, k) if isinstance(d, str) else d
                    for d, k in zip(dims, arg.shape, strict=True)
                )
            if arg.shape != dims:
                raise ValueError(f"input shape {arg.shape} does not match {dims}")
        args = matrix_functions(
            args,
            [shape.dims for shape in shapes],
            known,
            learn,
            kind,
        )
        for size, found in derived.items():
            expected = size_value(size, lengths)
            if expected is None:
                raise ValueError(
                    f"no array shows the size {size_parts(size)[0]} in {size}"
                )
            if found != expected:
                raise ValueError(
                    f"an axis has {found} entries, not {size} = {expected}"
                )
        n = lengths.pop("n", None)
        plan = lower(program, _policy(kind), n=n, programs=programs, lengths=lengths)
        result = run(plan, args, check=check)

        def typed(value):
            if isinstance(value, tuple):
                return tuple(map(typed, value))
            if jnp.asarray(value).dtype == bool:
                return value
            entry = COMPLEX if jnp.iscomplexobj(value) else None
            return jnp.asarray(value, dtype=_entry_dtype(kind, entry))

        return (result[0], typed(result[1])) if check else typed(result)

    return execute


def operator_executor(symbols, output, dtype, *, check=False):
    """Run an operator expression with space sizes taken from the inputs."""
    from ..numerical import lower, operator_program

    source = operator_program(symbols, output)

    def execute(*inputs):
        args = arrays(inputs, dtype)
        kind = _dtype(args)
        if any(map(callable, args)):
            # A sum can have a part whose size only a function shows.
            known = [
                k
                for k, (s, a) in enumerate(zip(symbols, args, strict=True))
                if not callable(a)
                and not isinstance(s.domain, DirectSum)
                and not isinstance(s.codomain, DirectSum)
            ]
            found, size_of = dimensions(
                [symbols[k] for k in known], [args[k] for k in known]
            )

            def size(space):
                try:
                    return size_of(space)
                except ValueError:
                    return None

            args = matrix_functions(
                args,
                [(s.codomain, s.domain) for s in symbols],
                size,
                found.__setitem__,
                kind,
            )
        sizes, _ = dimensions(symbols, args)
        return run(lower(source, _policy(kind), sizes=sizes), args, check=check)

    return execute
