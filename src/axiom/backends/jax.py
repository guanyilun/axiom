"""JAX interpretation of frozen array programs and typed linear expressions."""

import jax
import jax.numpy as jnp

from ..core import ONE, DirectSum, Entry, fold
from ..numerics import _OPS
from .interpret import Context, evaluate


def precision(dtype):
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
    args = tuple(map(jnp.asarray, inputs))
    if any(a.dtype.kind not in "iuf" for a in args):
        raise TypeError("expected real inputs")
    effective = precision(dtype) or jnp.result_type(*args, 1.0)
    return tuple(jnp.asarray(a, dtype=effective) for a in args)


def array_kernel(root, programs, shapes, dtype):
    ctx = Context(
        lambda fn, args: evaluate(programs[fn, False], args, ctx),
        arithmetic=lambda op, a, b: _OPS[type(op)](a, b),
        reduction=jnp.sum,
        # Pass Python literals so JAX keeps its weak typing rules.
        literal=lambda x: int(x) if x.denominator == 1 else float(x),
    )

    def kernel(*inputs):
        args = arrays(inputs, dtype)
        length = None
        for arg, shape in zip(args, shapes, strict=True):
            dims = shape.dims
            if dims == ("n",) and arg.ndim == 1:
                length = arg.shape[0] if length is None else length
                dims = (length,)
            if arg.shape != dims:
                raise ValueError(f"input shape {arg.shape} does not match {dims}")
        return jnp.asarray(
            evaluate(programs[root, False], args, ctx), dtype=args[0].dtype
        )

    return kernel


def dimensions(symbols, args):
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


def operator_kernel(symbols, output, dtype):
    def kernel(*inputs):
        args = arrays(inputs, dtype)
        _, size = dimensions(symbols, args)
        env = dict(zip(symbols, args, strict=True))

        def emit(node, children):
            if isinstance(node, Entry):
                return children[0][0, 0]
            if node.op == "var":
                return env[node]
            if node.op == "id":
                return jnp.eye(size(node.domain), dtype=args[0].dtype)
            if node.op == "zero":
                return jnp.zeros(
                    (size(node.codomain), size(node.domain)), dtype=args[0].dtype
                )
            a, *rest = children
            if node.op == "diagonal":
                return jnp.diag(a[:, 0])
            if node.op == "scale_rows":
                return a * rest[0]
            if node.op == "scale_cols":
                return a * rest[0].T
            if node.op == "inv":
                return jnp.linalg.inv(a)
            if node.op == "transpose":
                return a.T
            if node.op == "columns":
                return jnp.concatenate((a, rest[0]), axis=1)
            return {
                "solve": jnp.linalg.solve,
                "mul": jnp.matmul,
                "add": jnp.add,
                "sub": jnp.subtract,
            }[node.op](a, rest[0])

        return fold(output, emit)

    return kernel
