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
from dataclasses import replace
from fractions import Fraction

from ..core import (
    BOOL,
    REAL,
    At,
    Below,
    Binary,
    Constant,
    Expr,
    Full,
    Get,
    Length,
    Let,
    Loop,
    Mask,
    Pointwise,
    Power,
    Put,
    PutAt,
    Transpose,
    Tuple,
    Unary,
    Var,
    array_of,
    condition,
    reduce,
    shape_of,
)
from ..program import Program
from . import jaxpr_control
from .jaxpr_values import (
    FLAGS,
    Index,
    Integers,
    Unsupported,
    Value,
    evaluate,
    follow,
    integers,
    parameters,
)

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

    name = f"{primitive.name.replace('-', '_')}_p"
    return any(getattr(place, name, None) is primitive for place in (primitives, lax))


def only(value) -> int | Index:
    """The one integer in an array of size 1."""
    if isinstance(value, Integers) and value.entries.size == 1:
        return value.entries.item()
    if isinstance(value, Index) and math.prod(value.shape) == 1:
        return value
    raise Unsupported("a position that depends on the inputs, or several")


def checked(position: int | Index, size: int):
    """Refuse a position that can be out of range: JAX moves it."""
    if isinstance(position, Index):
        if position.offset or position.steps > size:
            raise Unsupported("a position next to a loop's index, or out of range")
    elif not 0 <= position < size:
        raise Unsupported("a position out of range")


def _literal(position: int, size: int) -> int:
    """This position as a program would write it: the last one is -1."""
    return position if 2 * position <= size else position - size


class _Reader:
    def __init__(self, inputs, sizes: dict[str, int], dtype: str):
        self.inputs = inputs
        self.sizes = sizes
        self.dtype = dtype
        self.bindings: list[tuple[Var, Expr]] = []
        self.loops = 0

    def constant(self, array, aval) -> Value | Integers:
        """One number, by its exact value."""
        if aval.shape != ():
            raise Unsupported("an array constant")
        value, dtype = array.item(), str(aval.dtype)
        if type(value) is int:
            return integers(array, dtype)
        if dtype == "bool":
            return Value(Constant(bool(value), BOOL), (), (), dtype)
        if type(value) is complex or not math.isfinite(value):
            raise Unsupported(f"the constant {value}")
        return Value(Constant(Fraction(value)), (), (), dtype)

    def bind(self, value):
        """Evaluate once, here, whether or not the value is used."""
        if not isinstance(value, Value) or isinstance(value.expr, Var | Constant):
            return value
        var = Var(f"r{len(self.bindings)}", value.expr.sort)
        self.bindings.append((var, value.expr))
        return replace(value, expr=var)

    def run(self, jaxpr, consts, args) -> list[Value | Integers]:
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

    def agree(self, value, aval, name):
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
        if not isinstance(value, Value):
            return
        followed = {value.axes[k]: value.shape[k] for k in value.followed}
        named = {k: self.sizes[d] for k, d in enumerate(shape_of(value.expr.sort))}
        if len(followed) != len(value.followed) or followed != named:
            raise Unsupported(f"{name} as an expression of shape {named}")

    def equation(self, eqn, args) -> list[Value | Integers]:
        name = eqn.primitive.name
        if not _is_jax(eqn.primitive):
            raise Unsupported(f"the primitive {name}, which is not JAX's own")
        if name in _CALLS:
            return self.call(eqn, args)
        if name in ("scan", "while", "cond"):
            return getattr(jaxpr_control, f"read_{name}")(self, eqn, args)
        if not any(isinstance(arg, Value) for arg in args):
            if name == "convert_element_type":
                return [self.converted(eqn, *args)]
            if any(isinstance(arg, Index) for arg in args):
                return [follow(eqn, args)]
            return [evaluate(eqn, args)]
        if name in ("dynamic_slice", "gather", "scatter"):
            return [getattr(self, f"_{name}")(eqn, *args)]
        if name == "eq" and any(arg.dtype in FLAGS[1:] for arg in args):
            return [self.selected(eqn, *args)]
        if not all(isinstance(arg, Value) for arg in args):
            raise Unsupported(f"{name} of integers and other numbers")
        if name in _ENTRYWISE:
            parameters(eqn)
            self.reals(name, args)
            return [self.entrywise(_ENTRYWISE[name], args, self.dtype)]
        if name in _COMPARISONS:
            parameters(eqn)
            self.reals(name, args)
            return [self.entrywise(lambda *x: condition(name, *x), args, "bool")]
        if name in _CONNECTIVES or name == "not":
            parameters(eqn)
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

    def selected(self, eqn, *args) -> Value:
        """Whether a condition that is stored as an integer is 0, or is 1."""
        parameters(eqn)
        flag, number = args if isinstance(args[0], Value) else args[::-1]
        if (
            not isinstance(number, Integers)
            or flag.dtype != number.dtype
            or number.shape not in ((), flag.shape)
        ):
            raise Unsupported("eq of integers and other numbers")
        found = set(number.entries.flat)
        if found == {0}:
            return self.entrywise(lambda c: Unary("not", c), [flag], "bool")
        if found == {1}:
            return replace(flag, dtype="bool")
        raise Unsupported("eq of a condition and other than 0 or 1")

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
        shapes = {a.shape for a in args if a.shape}
        if len({len(shape) for shape in shapes}) > 1:
            raise Unsupported(f"operands of shapes {sorted(shapes)}")
        shape = tuple(max(sizes) for sizes in zip(*shapes, strict=True))
        args = [self.ordered(self.stretched(a, shape)) for a in args]
        axes = {a.axes for a in args if a.followed}
        if len(axes) > 1:
            return self.rows(rule, args, shape, dtype)
        axes = axes.pop() if axes else (None,) * len(shape)
        return Value(rule(*(a.expr for a in args)), axes, shape, dtype)

    def stretched(self, value: Value, shape) -> Value:
        """The array with its axes of size 1 repeated to this shape."""
        for k, size in enumerate(value.shape):
            if size != shape[k]:
                if size != 1:
                    raise Unsupported(f"operands of shapes {value.shape} and {shape}")
                value = self.pick(value, k, 0)
        return replace(value, shape=shape) if value.shape else value

    def rows(self, rule, args, shape, dtype) -> Value:
        """The matrix whose row i is the rule applied to row i of each operand."""
        if len(shape) != 2:
            raise Unsupported("an array with more than two axes")
        along = [a for a in args if a.shape and a.axes[0] is not None]
        # An operand that has the axis knows its name, which its size may not.
        size = shape_of(along[0].expr.sort)[0] if along else self.name(shape[0])
        index = Var(f"m{self.loops}", Below(size))
        self.loops += 1

        def part(arg):
            if not any(arg is one for one in along):
                return arg.expr
            if isinstance(arg.expr.sort, Mask):
                # Only arrays of reals have an entry at a loop's index.
                return condition("eq", At(_indicator(arg.expr), index), _ONE)
            return At(arg.expr, index)

        row = rule(*map(part, args))
        loop = Loop(index, (), self.length(size), (), Tuple(()), row, each=True)
        return Value(loop, (0, 1), shape, dtype)

    def length(self, size: str) -> Length:
        """The length of an axis of this name. Only the inputs bring names."""
        return next(
            Length(var, k)
            for var in self.inputs
            for k, name in enumerate(shape_of(var.sort))
            if name == size
        )

    def whole(self, value: Value) -> Expr:
        """An expression with all the axes of the array."""
        value = self.ordered(value)
        if len(value.followed) == len(value.shape):
            return value.expr
        if value.expr.sort is REAL:
            return Full(value.expr, array_of(tuple(map(self.name, value.shape))))
        if value.axes == (0, None):
            # Each row repeats one entry of the vector.
            length = self.name(value.shape[1])
            return self.rows(
                lambda x: Full(x, array_of((length,))),
                [value],
                value.shape,
                value.dtype,
            ).expr
        return self.rows(lambda x: x, [value], value.shape, value.dtype).expr

    def name(self, size: int) -> str:
        names = [name for name, actual in self.sizes.items() if actual == size]
        if len(names) != 1:
            raise Unsupported(f"an axis of size {size}, which {len(names)} names have")
        return names[0]

    def reduction(self, eqn, op, value) -> Value:
        (axes,) = parameters(eqn, "axes")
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
        (axes,) = parameters(eqn, "axes")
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
        axis, backwards = parameters(eqn, "axis", "reverse")
        self.reals(eqn.primitive.name, [value])
        value = self.ordered(value)
        if backwards or value.axes[axis] is None:
            raise Unsupported(f"{eqn.primitive.name} in reverse or of equal entries")
        op = _RUNNING[eqn.primitive.name]
        return replace(value, expr=reduce(op, value.expr, value.axes[axis], True))

    _cumsum = _cumprod = _running

    def _integer_pow(self, eqn, value):
        (y,) = parameters(eqn, "y")
        self.reals("integer_pow", [value])
        power = Power(value.expr, abs(y))
        # 1 / x ** k is undefined at 0, where JAX returns an infinity.
        return replace(value, expr=Binary("div", _ONE, power) if y < 0 else power)

    def _round(self, eqn, value):
        (method,) = parameters(eqn, "rounding_method")
        self.reals("round", [value])
        if int(method) != 0:
            raise Unsupported("rounding halves to even")
        return self.entrywise(_function("lax_round"), [value], self.dtype)

    def _select_n(self, eqn, which, *cases):
        parameters(eqn)
        if which.dtype not in FLAGS or len(cases) != 2:
            raise Unsupported(f"select_n of {len(cases)} cases by {which.dtype}")
        self.reals("select_n", cases)
        # The cases are in the order of the values they belong to: False, True, or
        # 0, 1.
        no, yes = cases
        return self.entrywise(_function("where"), [which, yes, no], self.dtype)

    def _convert_element_type(self, eqn, value):
        dtype, _ = parameters(eqn, "new_dtype", "weak_type")
        if str(dtype) == value.dtype:
            return value
        if value.dtype in FLAGS:
            if str(dtype) in FLAGS:
                return replace(value, dtype=str(dtype))
            if str(dtype) == self.dtype:
                return self.entrywise(_indicator, [value], self.dtype)
            raise Unsupported(f"conversion of {value.dtype} to {dtype}")
        if not isinstance(value.expr, Constant):
            raise Unsupported(f"conversion of {value.dtype} to {dtype}")
        return self.exactly(value, value.expr.value, dtype)

    def converted(self, eqn, value) -> Value | Integers | Index:
        """The same for known integers and a loop's index."""
        dtype, _ = parameters(eqn, "new_dtype", "weak_type")
        if str(dtype) == value.dtype:
            return value
        if value.dtype != "bool" and str(dtype) in ("int32", "int64"):
            # Every known integer and every index fits int32.
            return replace(value, dtype=str(dtype))
        if isinstance(value, Index):
            # All integers up to this size are numbers of the kernel's type.
            exact = 2 ** (24 if self.dtype == "float32" else 53)
            if str(dtype) != self.dtype or value.steps > exact or value.offset:
                raise Unsupported(f"a loop's index as {dtype}")
            axes = (None,) * len(value.shape)
            return Value(Unary("real", value.var), axes, value.shape, self.dtype)
        if value.dtype == "bool" or value.shape:
            raise Unsupported(f"conversion of {value.dtype} to {dtype}")
        number = Fraction(value.entries.item())
        return self.exactly(Value(Constant(number), (), (), ""), number, dtype)

    def exactly(self, value: Value, number: Fraction, dtype) -> Value:
        """One number in the kernel's type, if it is not rounded there."""
        if str(dtype) != self.dtype or Fraction(dtype.type(number).item()) != number:
            raise Unsupported(f"{number} as {dtype}")
        return replace(value, dtype=self.dtype)

    def _copy(self, eqn, value):
        parameters(eqn)
        return value

    def _stop_gradient(self, eqn, value):
        parameters(eqn)
        return value

    def _broadcast_in_dim(self, eqn, value):
        shape, places = parameters(eqn, "shape", "broadcast_dimensions")
        axes: list[int | None] = [None] * len(shape)
        for k, place in enumerate(places):
            if value.shape[k] != shape[place]:
                # Only an axis of size 1 can be repeated.
                value = self.pick(value, k, 0)
        for axis, place in zip(value.axes, places, strict=True):
            axes[place] = axis
        return replace(value, axes=tuple(axes), shape=tuple(shape))

    def pick(self, value: Value, axis: int, position: int | Index) -> Value:
        """The same array with only this position of an axis, which stays, of size 1."""
        size, followed = value.shape[axis], value.axes[axis]
        checked(position, size)
        shape = tuple(1 if k == axis else s for k, s in enumerate(value.shape))
        if followed is None:
            return replace(value, shape=shape)
        expr = value.expr if followed == 0 else self.transposed(value.expr)
        axes = tuple(
            None if a is None or k == axis else 0 for k, a in enumerate(value.axes)
        )
        entry = (
            At(expr, position.var)
            if isinstance(position, Index)
            else Get(expr, _literal(position, size))
        )
        return replace(value, expr=entry, axes=axes, shape=shape)

    def window(self, value: Value, starts, sizes) -> Value:
        """From these starts, one position or all of each axis."""
        for k, (start, size) in enumerate(zip(starts, sizes, strict=True)):
            if size == 1:
                value = self.pick(value, k, start)
            elif size != value.shape[k] or start != 0:
                raise Unsupported("a part of an axis")
        return value

    def _dynamic_slice(self, eqn, value, *starts):
        (sizes,) = parameters(eqn, "slice_sizes")
        if not isinstance(value, Value):
            raise Unsupported("dynamic_slice of integers")
        return self.window(value, [only(start) for start in starts], sizes)

    def _squeeze(self, eqn, value):
        (removed,) = parameters(eqn, "dimensions")
        removed = [k % len(value.shape) for k in removed]
        for k in removed:
            if value.shape[k] != 1:
                raise Unsupported("squeeze of a longer axis")
            value = self.pick(value, k, 0)
        kept = [k for k in range(len(value.shape)) if k not in removed]
        return replace(
            value,
            axes=tuple(value.axes[k] for k in kept),
            shape=tuple(value.shape[k] for k in kept),
        )

    def _slice(self, eqn, value):
        """All of an axis, or one position of it."""
        first, after, steps = parameters(
            eqn, "start_indices", "limit_indices", "strides"
        )
        if steps is not None and any(step != 1 for step in steps):
            raise Unsupported("a slice with steps")
        for k, (a, b) in enumerate(zip(first, after, strict=True)):
            size = value.shape[k]
            if not 0 <= a < b <= size:
                raise Unsupported("a slice out of range")
            if b == a + 1:
                value = self.pick(value, k, a)
            elif (a, b) != (0, size):
                raise Unsupported("a part of an axis")
        return value

    def _scatter(self, eqn, value, places, new):
        """Replace the entry of a vector, or row of a matrix, at one position.

        One position is sorted and not repeated, so JAX may be promised both. It is
        in range, so what JAX does with others does not matter.
        """
        if isinstance(places, Value) or places.shape != (1,):
            raise Unsupported("scatter to other than one known position")
        numbers, _, _, _, constants, function = parameters(
            eqn,
            "dimension_numbers",
            "indices_are_sorted",
            "unique_indices",
            "mode",
            "update_consts",
            "update_jaxpr",
        )
        row = tuple(range(len(value.shape) - 1))
        if (
            tuple(numbers.update_window_dims) != row
            or tuple(numbers.inserted_window_dims) != (0,)
            or tuple(numbers.scatter_dims_to_operand_dims) != (0,)
            or tuple(numbers.operand_batching_dims)
            or tuple(numbers.scatter_indices_batching_dims)
            or constants
            or function is not None
        ):
            raise Unsupported("scatter of other than one entry or row")
        if not isinstance(value, Value) or not isinstance(new, Value):
            raise Unsupported("scatter of integers")
        self.reals("scatter", [value, new])
        position, size = only(places), value.shape[0]
        checked(position, size)
        if new.shape != value.shape[1:]:
            raise Unsupported("scatter of part of a row")
        # A real fills the row.
        entry = new.expr if new.expr.sort is REAL else self.whole(new)
        expr = (
            PutAt(self.whole(value), position.var, entry)
            if isinstance(position, Index)
            else Put(self.whole(value), _literal(position, size), entry)
        )
        return Value(expr, tuple(range(len(value.shape))), value.shape, value.dtype)

    def _gather(self, eqn, value, starts):
        """One window, or all rows in their order, as ``vmap`` takes them.

        In the second case window b has one position of one axis, which is b, and all
        of every other axis, so the result is the same array.
        """
        import numpy as np

        if not isinstance(value, Value) or isinstance(starts, Value):
            raise Unsupported("gather other than numbers at known positions")
        numbers, sizes, _, is_sorted, unique = parameters(
            eqn,
            "dimension_numbers",
            "slice_sizes",
            "mode",
            "indices_are_sorted",
            "unique_indices",
        )
        rank, started = len(value.shape), tuple(numbers.start_index_map)
        places = tuple(numbers.offset_dims)
        if (
            tuple(numbers.collapsed_slice_dims)
            or tuple(numbers.operand_batching_dims)
            or tuple(numbers.start_indices_batching_dims)
            or not starts.shape
            or starts.shape[-1] != len(started)
            or len(set(started)) != len(started)
            or len(places) != rank
        ):
            raise Unsupported("gather of other than rows")
        if starts.shape == (1,):
            # One window is sorted and unique, so JAX may be promised both.
            position = only(starts)
            first = [position if k in started else 0 for k in range(rank)]
            return self.window(value, first, sizes)
        if len(starts.shape) != 2 or not isinstance(starts, Integers):
            raise Unsupported("gather at other than one or all positions")
        if is_sorted or unique:
            raise Unsupported("gather with a promise about its positions")
        count = starts.shape[0]
        rows = []
        for k, size in enumerate(value.shape):
            first = np.zeros(count, dtype="int64")
            if k in started:
                first = starts.entries[:, started.index(k)]
            if sizes[k] == 1 and count == size and (first == np.arange(size)).all():
                rows.append(k)
            elif sizes[k] != size or first.any():
                raise Unsupported("gather of other than all rows in order")
        # Two axes give a diagonal, unless both have one position.
        if not rows or (len(rows) > 1 and count > 1):
            raise Unsupported("gather of other than rows")
        axes: list[int | None] = [None] * (rank + 1)
        shape = [count] * (rank + 1)
        for k, place in enumerate(places):
            axes[place] = None if k == rows[0] else value.axes[k]
            shape[place] = sizes[k]
        (batch,) = set(range(rank + 1)) - set(places)
        axes[batch] = value.axes[rows[0]]
        return replace(value, axes=tuple(axes), shape=tuple(shape))

    def _reshape(self, eqn, value):
        """Only adding and removing axes of size 1."""
        (shape, _) = parameters(eqn, "new_sizes", "dimensions")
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
        (order,) = parameters(eqn, "permutation")
        return replace(
            value,
            axes=tuple(value.axes[k] for k in order),
            shape=tuple(value.shape[k] for k in order),
        )

    def _dot_general(self, eqn, left, right):
        numbers, kind = parameters(eqn, "dimension_numbers", "preferred_element_type")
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
    reader = _Reader(inputs, sizes, dtype)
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
