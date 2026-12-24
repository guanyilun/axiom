"""Read a jaxpr back as a program over exact real numbers.

The reader checks what ``axiom.backends.jax_program`` compiled, so it must not
share code with it or with ``axiom.numerical``: each rule below follows the
documentation of the JAX primitive. It refuses whatever it does not know, down
to a parameter of a primitive. Every operation of the jaxpr stays in the
program, also when its result is unused, so the program is defined only where
all of them are.
"""

import math
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction

from ..core import (
    BOOL,
    REAL,
    Binary,
    Constant,
    Expr,
    Full,
    Let,
    Mask,
    Pointwise,
    Power,
    Transpose,
    Unary,
    Var,
    array_of,
    condition,
    reduce,
    shape_of,
)
from ..program import Program


class Unsupported(ValueError):
    """The jaxpr contains something the reader has no rule for."""


@dataclass(frozen=True)
class Value:
    """An array of the jaxpr: an expression, and how it fills the array.

    Entry k of ``axes`` is the axis of the expression that axis k of the array
    follows, or None where all entries along axis k are equal. So broadcasting
    and axes of size 1 need no expression of their own.
    """

    expr: Expr
    axes: tuple[int | None, ...]
    shape: tuple[int, ...]
    dtype: str

    @property
    def followed(self) -> tuple[int, ...]:
        return tuple(k for k, a in enumerate(self.axes) if a is not None)


# Primitives that are one function of the core language, by name.
_FUNCTIONS = {
    "abs": "abs",
    "acos": "arccos",
    "acosh": "arccosh",
    "asin": "arcsin",
    "asinh": "arcsinh",
    "atan": "arctan",
    "atanh": "arctanh",
    "cbrt": "cbrt",
    "ceil": "ceil",
    "cos": "cos",
    "cosh": "cosh",
    "exp": "exp",
    "exp2": "exp2",
    "floor": "floor",
    "log": "log",
    "log2": "log2",
    "max": "maximum",
    "min": "minimum",
    "pow": "power",
    "rem": "fmod",
    "sign": "sign",
    "sin": "sin",
    "sinh": "sinh",
    "sqrt": "sqrt",
    "tan": "tan",
    "tanh": "tanh",
}
_ONE = Constant(1)


def _function(name):
    return lambda *args: Pointwise(name, args)


def _log1p(x):
    return Pointwise("log", (Binary("add", _ONE, x),))


def _indicator(c):
    return Pointwise("where", (c, _ONE, Constant(0)))


def _binary(op):
    return lambda a, b: Binary(op, a, b)


# Real functions of reals, applied at each entry.
_ENTRYWISE = {
    **{primitive: _function(name) for primitive, name in _FUNCTIONS.items()},
    **{op: _binary(op) for op in ("add", "sub", "mul", "div")},
    "neg": lambda x: Unary("neg", x),
    "square": lambda x: Power(x, 2),
    "expm1": lambda x: Binary("sub", Pointwise("exp", (x,)), _ONE),
    "log1p": _log1p,
    "rsqrt": lambda x: Binary("div", _ONE, Pointwise("sqrt", (x,))),
    "logistic": lambda x: Binary(
        "div",
        _ONE,
        Binary("add", _ONE, Pointwise("exp", (Unary("neg", x),))),
    ),
    # The smallest, the operand and the largest value, in this order.
    "clamp": lambda low, x, high: Pointwise(
        "minimum", (Pointwise("maximum", (low, x)), high)
    ),
}
_COMPARISONS = ("eq", "ne", "lt", "le", "gt", "ge")
_CONNECTIVES = ("and", "or")
_REDUCTIONS = {
    "reduce_sum": "sum",
    "reduce_prod": "prod",
    "reduce_max": "max",
    "reduce_min": "min",
}
_RUNNING = {"cumsum": "sum", "cumprod": "prod"}
# Calls whose value is that of the jaxpr in this parameter.
_CALLS = {
    "jit": "jaxpr",
    "custom_jvp_call": "call_jaxpr",
}
# Parameters of these calls that do not change the value.
_CALL_PARAMETERS = {
    "ctx_mesh",
    "donated_invars",
    "in_layouts",
    "in_shardings",
    "inline",
    "jvp",
    "jvp_jaxpr_fun",
    "keep_unused",
    "name",
    "num_consts",
    "out_layouts",
    "out_shardings",
    "symbolic_zeros",
}


def _is_jax(primitive) -> bool:
    """Whether this is JAX's own primitive, not another one of the same name."""
    from jax import lax
    from jax.extend.core import primitives

    name = f"{primitive.name}_p"
    return any(getattr(place, name, None) is primitive for place in (primitives, lax))


def _parameters(eqn, *known) -> tuple:
    """The values of these parameters. Any other must be absent or None."""
    params = dict(eqn.params)
    values = tuple(params.pop(name) for name in known)
    left = [name for name, value in params.items() if value is not None]
    if left:
        raise Unsupported(f"{eqn.primitive.name} with {', '.join(left)}")
    return values


class _Reader:
    def __init__(self, sizes: dict[str, int], dtype: str):
        self.sizes = sizes
        self.dtype = dtype
        self.bindings: list[tuple[Var, Expr]] = []

    def constant(self, array, aval) -> Value:
        """One number, by its exact value."""
        if aval.shape != ():
            raise Unsupported("an array constant")
        value, dtype = array.item(), str(aval.dtype)
        if dtype == "bool":
            return Value(Constant(bool(value), BOOL), (), (), dtype)
        if not math.isfinite(value):
            raise Unsupported(f"the constant {value}")
        return Value(Constant(Fraction(value)), (), (), dtype)

    def bind(self, value: Value) -> Value:
        """Evaluate once, here, whether or not the value is used."""
        if isinstance(value.expr, Var | Constant):
            return value
        var = Var(f"r{len(self.bindings)}", value.expr.sort)
        self.bindings.append((var, value.expr))
        return replace(value, expr=var)

    def run(self, jaxpr, consts, args) -> list[Value]:
        """The results of a jaxpr at these arguments."""
        import numpy as np

        env = {
            var: self.constant(np.asarray(const), var.aval)
            for var, const in zip(jaxpr.constvars, consts, strict=True)
        }
        for var, arg in zip(jaxpr.invars, args, strict=True):
            self.agree(arg, var.aval, "an argument")
            env[var] = arg

        def read(atom):
            if hasattr(atom, "val"):
                return self.constant(np.asarray(atom.val), atom.aval)
            return env[atom]

        used = Counter(
            atom
            for atoms in (*(eqn.invars for eqn in jaxpr.eqns), jaxpr.outvars)
            for atom in atoms
            if not hasattr(atom, "val")
        )
        for eqn in jaxpr.eqns:
            if eqn.effects:
                raise Unsupported(f"{eqn.primitive.name} with effects")
            results = self.equation(eqn, [read(atom) for atom in eqn.invars])
            for var, result in zip(eqn.outvars, results, strict=True):
                self.agree(result, var.aval, eqn.primitive.name)
                # A value used once stays inside the expression that uses it.
                env[var] = result if used[var] == 1 else self.bind(result)
        return [read(atom) for atom in jaxpr.outvars]

    @staticmethod
    def agree(value: Value, aval, name):
        """What JAX says about the result must be what the rule gave."""
        if 0 in aval.shape:
            # The largest of no entries, or whether all of them hold, does not
            # follow from the value they would have.
            raise Unsupported(f"{name} without entries")
        if value.shape != aval.shape or value.dtype != str(aval.dtype):
            raise Unsupported(
                f"{name} gives {value.dtype}{list(value.shape)}, not"
                f" {aval.dtype}{list(aval.shape)}"
            )

    def equation(self, eqn, args) -> list[Value]:
        name = eqn.primitive.name
        if not _is_jax(eqn.primitive):
            raise Unsupported(f"the primitive {name}, which is not JAX's own")
        if name in _CALLS:
            return self.call(eqn, args)
        if name in _ENTRYWISE:
            _parameters(eqn)
            self.reals(name, args)
            return [self.entrywise(_ENTRYWISE[name], args, self.dtype)]
        if name in _COMPARISONS:
            _parameters(eqn)
            self.reals(name, args)
            return [self.entrywise(lambda *x: condition(name, *x), args, "bool")]
        if name in _CONNECTIVES or name == "not":
            _parameters(eqn)
            self.kinds(name, args, "bool")
            rule = (
                (lambda x: Unary("not", x))
                if name == "not"
                else lambda *x: condition(name, *x)
            )
            return [self.entrywise(rule, args, "bool")]
        if name in _REDUCTIONS:
            return [self.reduction(eqn, _REDUCTIONS[name], *args)]
        rule = getattr(self, f"_{name}", None)
        if rule is None:
            raise Unsupported(f"the primitive {name}")
        return [rule(eqn, *args)]

    def kinds(self, name, args, dtype):
        for arg in args:
            if arg.dtype != dtype:
                raise Unsupported(f"{name} of {arg.dtype}")

    def reals(self, name, args):
        self.kinds(name, args, self.dtype)

    def call(self, eqn, args):
        name = eqn.primitive.name
        params = dict(eqn.params)
        inner = params.pop(_CALLS[name])
        if params.get("compiler_options_kvs") == ():
            del params["compiler_options_kvs"]
        left = {
            k for k, v in params.items() if k not in _CALL_PARAMETERS and v is not None
        }
        if left:
            raise Unsupported(f"{name} with {', '.join(sorted(left))}")
        # The callee may ignore an argument, whose value must still exist.
        return self.run(inner.jaxpr, inner.consts, [self.bind(a) for a in args])

    def ordered(self, value: Value) -> Value:
        """The same array, with the expression's axes in the array's order."""
        axes = [a for a in value.axes if a is not None]
        if axes == sorted(axes):
            return value
        swapped = tuple(a if a is None else 1 - a for a in value.axes)
        return replace(value, expr=self.transposed(value.expr), axes=swapped)

    @staticmethod
    def transposed(expr):
        if isinstance(expr.sort, Mask):
            raise Unsupported("the transpose of a condition")
        return Transpose(expr)

    def entrywise(self, rule, args, dtype) -> Value:
        """A function of the entries at the same place. Scalars apply everywhere."""
        args = [self.ordered(a) for a in args]
        shapes = {a.shape for a in args if a.shape}
        if len(shapes) > 1:
            raise Unsupported(f"operands of shapes {sorted(shapes)}")
        shape = shapes.pop() if shapes else ()
        axes = {a.axes for a in args if a.followed}
        if len(axes) > 1:
            raise Unsupported("a vector repeated along the axis of a matrix")
        axes = axes.pop() if axes else (None,) * len(shape)
        return Value(rule(*(a.expr for a in args)), axes, shape, dtype)

    def whole(self, value: Value) -> Expr:
        """An expression with all the axes of the array."""
        value = self.ordered(value)
        if len(value.followed) == len(value.shape):
            return value.expr
        if value.followed or value.expr.sort is not REAL:
            raise Unsupported("a value repeated along one axis")
        return Full(value.expr, array_of(tuple(map(self.name, value.shape))))

    def name(self, size: int) -> str:
        names = [name for name, actual in self.sizes.items() if actual == size]
        if len(names) != 1:
            raise Unsupported(f"an axis of size {size}, which {len(names)} names have")
        return names[0]

    def reduction(self, eqn, op, value) -> Value:
        (axes,) = _parameters(eqn, "axes")
        self.reals(eqn.primitive.name, [value])
        value = self.ordered(value)
        expr = value.expr
        # Combining k equal entries.
        repeated = math.prod(value.shape[a] for a in axes if value.axes[a] is None)
        combined = [value.axes[a] for a in axes if value.axes[a] is not None]
        if len(combined) == 1 and len(shape_of(expr.sort)) == 2:
            expr = reduce(op, expr, combined[0])
        elif combined:
            expr = reduce(op, expr)
        if repeated != 1 and op == "sum":
            expr = Binary("mul", Constant(repeated), expr)
        elif repeated != 1 and op == "prod":
            expr = Power(expr, repeated)
        return self.remaining(replace(value, expr=expr), axes)

    @staticmethod
    def remaining(value, removed) -> Value:
        """Drop axes of the array, and count the expression's axes again."""
        kept = [k for k in range(len(value.shape)) if k not in removed]
        rank = iter(range(2))
        return replace(
            value,
            axes=tuple(None if value.axes[k] is None else next(rank) for k in kept),
            shape=tuple(value.shape[k] for k in kept),
        )

    def _truth(self, eqn, op, value) -> Value:
        (axes,) = _parameters(eqn, "axes")
        self.kinds(eqn.primitive.name, [value], "bool")
        if not set(value.followed) <= set(axes):
            raise Unsupported(f"{eqn.primitive.name} along one axis")
        expr = Unary(op, value.expr) if value.followed else value.expr
        return self.remaining(replace(value, expr=expr), axes)

    def _reduce_and(self, eqn, value):
        return self._truth(eqn, "all", value)

    def _reduce_or(self, eqn, value):
        return self._truth(eqn, "any", value)

    def _running(self, eqn, value) -> Value:
        axis, backwards = _parameters(eqn, "axis", "reverse")
        self.reals(eqn.primitive.name, [value])
        value = self.ordered(value)
        if backwards or value.axes[axis] is None:
            raise Unsupported(f"{eqn.primitive.name} in reverse or of equal entries")
        op = _RUNNING[eqn.primitive.name]
        return replace(value, expr=reduce(op, value.expr, value.axes[axis], True))

    _cumsum = _cumprod = _running

    def _integer_pow(self, eqn, value):
        (y,) = _parameters(eqn, "y")
        self.reals("integer_pow", [value])
        power = Power(value.expr, abs(y))
        # 1 / x ** k is undefined at 0, where JAX returns an infinity.
        return replace(value, expr=Binary("div", _ONE, power) if y < 0 else power)

    def _round(self, eqn, value):
        (method,) = _parameters(eqn, "rounding_method")
        self.reals("round", [value])
        if int(method) != 0:
            raise Unsupported("rounding halves to even")
        return self.entrywise(_function("lax_round"), [value], self.dtype)

    def _select_n(self, eqn, which, *cases):
        _parameters(eqn)
        self.kinds("select_n by", [which], "bool")
        self.reals("select_n", cases)
        # The cases are in the order of the values they belong to: False, True.
        no, yes = cases
        return self.entrywise(_function("where"), [which, yes, no], self.dtype)

    def _convert_element_type(self, eqn, value):
        dtype, _ = _parameters(eqn, "new_dtype", "weak_type")
        if str(dtype) == value.dtype:
            return value
        if str(dtype) != self.dtype:
            raise Unsupported(f"conversion of {value.dtype} to {dtype}")
        if value.dtype == "bool":
            return self.entrywise(_indicator, [value], self.dtype)
        # Another precision or an integer: only a number that is not rounded.
        if (
            not isinstance(value.expr, Constant)
            or Fraction(dtype.type(value.expr.value).item()) != value.expr.value
        ):
            raise Unsupported(f"conversion of {value.dtype} to {dtype}")
        return replace(value, dtype=self.dtype)

    def _copy(self, eqn, value):
        _parameters(eqn)
        return value

    def _stop_gradient(self, eqn, value):
        _parameters(eqn)
        return value

    def _broadcast_in_dim(self, eqn, value):
        shape, places = _parameters(eqn, "shape", "broadcast_dimensions")
        axes = [None] * len(shape)
        for size, axis, place in zip(value.shape, value.axes, places, strict=True):
            if axis is not None and size != shape[place]:
                raise Unsupported("an array of size 1 repeated")
            axes[place] = axis
        return replace(value, axes=tuple(axes), shape=tuple(shape))

    def _squeeze(self, eqn, value):
        (removed,) = _parameters(eqn, "dimensions")
        if any(value.axes[k] is not None for k in removed):
            raise Unsupported("squeeze of an axis with a named size")
        kept = [k for k in range(len(value.shape)) if k not in removed]
        return replace(
            value,
            axes=tuple(value.axes[k] for k in kept),
            shape=tuple(value.shape[k] for k in kept),
        )

    def _reshape(self, eqn, value):
        """Only adding and removing axes of size 1."""
        (shape, _) = _parameters(eqn, "new_sizes", "dimensions")
        if eqn.params["dimensions"] is not None:
            raise Unsupported("reshape with dimensions")
        if any(value.shape[k] == 1 for k in value.followed):
            raise Unsupported("reshape of an axis with a named size 1")
        long = [k for k, size in enumerate(value.shape) if size != 1]
        if [value.shape[k] for k in long] != [size for size in shape if size != 1]:
            raise Unsupported("reshape that moves entries")
        rest = iter(long)
        axes = tuple(None if size == 1 else value.axes[next(rest)] for size in shape)
        return replace(value, axes=axes, shape=tuple(shape))

    def _transpose(self, eqn, value):
        (order,) = _parameters(eqn, "permutation")
        return replace(
            value,
            axes=tuple(value.axes[k] for k in order),
            shape=tuple(value.shape[k] for k in order),
        )

    def _dot_general(self, eqn, left, right):
        numbers, kind = _parameters(eqn, "dimension_numbers", "preferred_element_type")
        self.reals("dot_general", [left, right])
        (summed, batch) = numbers
        if any(batch) or [len(s) for s in summed] != [1, 1]:
            raise Unsupported("dot_general over other than one pair of axes")
        if kind is not None and str(kind) != self.dtype:
            raise Unsupported(f"dot_general in {kind}")
        if any(len(v.shape) > 2 for v in (left, right)):
            raise Unsupported("dot_general of more than two axes")
        a, b = self.whole(left), self.whole(right)
        # matmul sums over the last axis on the left and the first on the right.
        if len(left.shape) == 2 and summed[0][0] == 0:
            a = self.transposed(a)
        if len(right.shape) == 2 and summed[1][0] == 1:
            b = self.transposed(b)
        product = Binary("matmul", a, b)
        free = [
            size
            for value, (axis,) in zip((left, right), summed, strict=True)
            for k, size in enumerate(value.shape)
            if k != axis
        ]
        return Value(product, tuple(range(len(free))), tuple(free), self.dtype)


def read(closed, inputs: tuple[Var, ...], sizes: dict[str, int], dtype: str) -> Program:
    """The program over these inputs that a jaxpr computes with exact numbers.

    ``sizes`` gives the number each named size stood for when JAX traced the
    kernel. The program equals the kernel only at these sizes: a length in the
    jaxpr is the number itself.
    """
    if dtype not in ("float32", "float64"):
        raise Unsupported(f"kernels of {dtype}")
    if any(type(k) is not int or k <= 0 for k in sizes.values()):
        raise Unsupported("an axis without entries")
    reader = _Reader(sizes, dtype)
    args = []
    for var in inputs:
        named = shape_of(var.sort)
        shape = tuple(sizes[d] for d in named)
        args.append(Value(var, tuple(range(len(named))), shape, dtype))
    try:
        results = reader.run(closed.jaxpr, closed.consts, args)
        if len(results) != 1:
            raise Unsupported(f"{len(results)} results")
        reader.reals("a result", results)
        body = reader.whole(results[0])
    except Unsupported:
        raise
    except (TypeError, ValueError) as error:
        # The core language has no such expression, such as axes of two names.
        raise Unsupported(str(error)) from error
    for var, value in reversed(reader.bindings):
        body = Let(var, value, body)
    return Program(inputs, body)
