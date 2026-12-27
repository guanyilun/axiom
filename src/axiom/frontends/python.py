"""Read the supported source subset without executing user functions."""

import ast
import cmath
import inspect
import math
import textwrap
from collections import ChainMap
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from types import ModuleType

from .. import ops
from ..array_ops import CONDITIONS
from ..array_ops import size as vector_size
from ..array_ops import sum as vector_sum
from ..core import (
    BOOL,
    COMPLEX,
    NUMBERS,
    REAL,
    Apply,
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
    Index,
    Length,
    Let,
    Loop,
    Mask,
    Matrix,
    Pointwise,
    Power,
    Put,
    PutAt,
    Rearrange,
    Stack,
    Transpose,
    Tuple,
    Unary,
    Var,
    While,
    alike,
    complex_of,
    condition,
    entry_of,
    mappable,
    named,
    part_of,
    reduce,
    shape_of,
)
from ..indexing import UPDATES
from ..indexing import At as _At
from ..indexing import read as read_entry
from ..indexing import update as update_entry
from ..interpret import ARITHMETIC, RELATIONS, step, value_sort
from ..program import Program
from ..recording import constant_calls
from ..reductions import REDUCTIONS, Reduction
from ..shapes import SHAPINGS, Shaping, dims, flatten, nested, put, record, take
from .loops import (
    check_mapped,
    check_outputs,
    check_states,
    fori_loop,
    literal_steps,
    loop_index,
    mapped_axes,
    rows_of,
    scan,
    vmap,
    while_loop,
)
from .tracing import cond


class _Recorded:
    """A value being lowered from source, passed to composites such as mean.

    Arithmetic and the symbolic protocol of ``array_ops`` build nodes, so a
    composite written in Python lowers to the primitives it uses.
    """

    __slots__ = ("_binary", "_build", "_length", "_table", "pair")

    def __init__(self, pair, build, binary, table, length=None):
        self.pair, self._build, self._binary, self._table = pair, build, binary, table
        # The length of an array that a name for a number stands for.
        self._length = length

    def _wrap(self, pair):
        return _Recorded(pair, self._build, self._binary, self._table)

    def _lift(self, other):
        if isinstance(other, _Recorded):
            return other.pair
        if type(other) in (int, float) or (
            type(other) is complex and isinstance(self.pair, Expr)
        ):
            return self._build(Constant, {"value": other}, [])
        raise TypeError(f"unsupported operand: {type(other).__name__}")

    def _op(self, op, other, reverse=False):
        a, b = self.pair, self._lift(other)
        if reverse:
            a, b = b, a
        return self._wrap(self._binary(op, [a, b], self._table, "unsupported operator"))

    def __add__(self, other):
        return self._op(ast.Add(), other)

    def __radd__(self, other):
        return self._op(ast.Add(), other, True)

    def __sub__(self, other):
        return self._op(ast.Sub(), other)

    def __rsub__(self, other):
        return self._op(ast.Sub(), other, True)

    def __mul__(self, other):
        return self._op(ast.Mult(), other)

    def __rmul__(self, other):
        return self._op(ast.Mult(), other, True)

    def __truediv__(self, other):
        return self._op(ast.Div(), other)

    def __rtruediv__(self, other):
        return self._op(ast.Div(), other, True)

    def __matmul__(self, other):
        return self._op(ast.MatMult(), other)

    def __neg__(self):
        return self._wrap(self._build(Unary, {"op": "neg"}, [self.pair]))

    # Comparisons, for where(x < 0, ...) in a composite, as traced values have
    # them; a > b is b < a, as in the traced programs.
    def _compare(self, op, other, reverse=False):
        children = [self.pair, self._lift(other)]
        if reverse:
            children.reverse()
        return self._wrap(
            self._binary(op, children, RELATIONS, "unsupported comparison")
        )

    def __lt__(self, other):
        return self._compare(ast.Lt(), other)

    def __le__(self, other):
        return self._compare(ast.LtE(), other)

    def __gt__(self, other):
        return self._compare(ast.Lt(), other, True)

    def __ge__(self, other):
        return self._compare(ast.LtE(), other, True)

    def __eq__(self, other):
        return self._compare(ast.Eq(), other)

    def __ne__(self, other):
        return self._compare(ast.NotEq(), other)

    def __and__(self, other):
        return self._wrap(
            self._build(Binary, {"op": "and"}, [self.pair, self._lift(other)])
        )

    def __or__(self, other):
        return self._wrap(
            self._build(Binary, {"op": "or"}, [self.pair, self._lift(other)])
        )

    def __invert__(self):
        return self._wrap(self._build(Unary, {"op": "not"}, [self.pair]))

    def __pow__(self, exponent):
        if type(exponent) is not int:
            raise ValueError("power requires a literal integer")
        return self._wrap(self._build(Power, {"exponent": exponent}, [self.pair]))

    def _axiom_sum(self):
        return self._wrap(self._build(Unary, {"op": "sum"}, [self.pair]))

    def _axiom_reduce(self, reduction, axis):
        if not isinstance(self.pair, Expr):
            # Arrays of fixed size; those of length n are captured programs.
            return reduction.written_out(self, axis)
        array = self.pair
        if not named(array.sort):
            raise TypeError(f"{reduction.name} expects an array")
        if reduction.running and axis is None and isinstance(array.sort, Matrix):
            raise TypeError(f"{reduction.name} of a matrix needs an axis")
        return self._wrap(reduce(reduction.op, array, axis, reduction.running))

    def _axiom_fourier(self, kind, length=None):
        arg = self.pair if kind == "rfft" else complex_of(self.pair)
        if length is None:
            return self._wrap(Fourier(arg, kind))
        # Python computes the array whose length this is, which can be undefined.
        result = Fourier(arg, kind, length.size)
        return self._wrap(Let(Var("unused", REAL), length, result))

    def _axiom_known_length(self):
        return self.pair if isinstance(self.pair, Length) else self._length

    def _axiom_eye(self, length):
        return self._wrap(Eye(length))

    @property
    def T(self):
        return self._wrap(self._build(Transpose, {}, [self.pair]))

    def _part(self, op):
        if not isinstance(self.pair, Expr):
            raise TypeError("arrays of fixed size are real")
        return self._wrap(part_of(op, self.pair))

    @property
    def real(self):
        return self._part("real_part")

    @property
    def imag(self):
        return self._part("imag_part")

    def conj(self):
        return self._part("conj")

    conjugate = conj

    @property
    def at(self):
        return _At(self)

    def _axiom_axes(self):
        if not isinstance(self.pair, Expr):
            raise TypeError("this function expects an array with named sizes")
        return len(shape_of(self.pair.sort))

    def _axiom_get(self, k):
        return self._wrap((Get if type(k) is int else At)(self.pair, k))

    def _axiom_put(self, k, value):
        new = self._lift(value)
        if entry_of(self.pair.sort) is COMPLEX:
            new = complex_of(new)
        if type(k) is int:
            return self._wrap(Put(self.pair, k, new))
        return self._wrap(PutAt(self.pair, k, new))

    def _axiom_full(self, value):
        """An array like this one whose every entry is one number."""
        if isinstance(self.pair, Expr):
            value = self._lift(value)
            if entry_of(self.pair.sort) is COMPLEX:
                value = complex_of(value)
            full = Full(value, self.pair.sort)
            # Python computes the array too, which can be undefined.
            unused = Var("unused", self.pair.sort)
            kept = full if isinstance(self.pair, Var) else Let(unused, self.pair, full)
            return self._wrap(kept)
        value = self._wrap(self._lift(value))
        return record(
            lambda x, v: nested((v,) * len(flatten(x)), dims(x)), (self, value)
        )

    def _axiom_update(self, index, name, value):
        if isinstance(self.pair, Expr):
            return update_entry(self, index, name, value)
        # An array of fixed size: move entries, after arithmetic on the chosen ones.
        value = self._wrap(self._lift(value))
        if (combine := UPDATES[name]) is not None:
            value = combine(self._axiom_take(index), value)
        return record(lambda x, new: put(x, index, new), (self, value))

    def _axiom_take(self, index):
        """Entries of an array of fixed size at literal indices."""
        shape = self._axiom_shape()
        if len(index) > len(shape):
            raise ValueError("too many indices")
        if not all(type(k) is int for k in index):
            return record(lambda x: take(x, index), (self,))
        if any(not -d <= k < d for k, d in zip(index, shape, strict=False)):
            raise ValueError("expected an in-bounds literal index")
        index = tuple(k % d for k, d in zip(index, shape, strict=False))
        return self._wrap(self._build(Index, {"index": index}, [self.pair]))

    def _axiom_entry(self, k):
        return self._wrap(self._build(Index, {"index": k}, [self.pair]))

    def _axiom_size(self, axis):
        if isinstance(self.pair, Expr):
            axes = len(shape_of(self.pair.sort))
            if type(axis) is not int or not -axes <= axis < axes:
                raise ValueError(f"axis {axis} is out of range for {axes} dimensions")
            return self._wrap(Length(self.pair, axis % axes))
        axes = len(self._axiom_shape())
        if type(axis) is not int or not -axes <= axis < axes:
            raise ValueError(f"axis {axis} is out of range for {axes} dimensions")
        array = self._build(Transpose, {}, [self.pair]) if axis % axes else self.pair
        return self._wrap(self._build(Length, {}, [array]))

    def _axiom_quantify(self, op):
        node = self.pair
        if isinstance(node, Expr) and node.sort is BOOL:
            return self
        return self._wrap(self._build(Unary, {"op": op}, [node]))

    def _axiom_length(self):
        node = self.pair
        if isinstance(node, Expr) and isinstance(node.sort, Matrix):
            # The number of entries, as numpy.size.
            return self._wrap(Binary("mul", Length(node), Length(node, 1)))
        if isinstance(node, Expr) and isinstance(node.sort, Stack):
            raise TypeError("the size of a stack of matrices needs an axis")
        rows = self._wrap(self._build(Length, {}, [node]))
        array = None if isinstance(node, Expr) else node[0]
        if array is not None and len(shape_of(array.sort)) == 2:
            return rows * self._axiom_size(1)
        return rows

    def _axiom_shape(self):
        node = self.pair if isinstance(self.pair, Expr) else self.pair[0]
        shape = shape_of(node.sort)
        if any(isinstance(d, str) for d in shape):
            raise TypeError("expected an array of fixed size")
        return shape

    def _axiom_rearrange(self, arrays, entries, shape):
        children = [self._lift(a) for a in arrays]
        if not shape:
            raise TypeError("expected an array")
        parameters = {"entries": entries, "shape": shape}
        return self._wrap(self._build(Rearrange, parameters, children))

    def _axiom_apply(self, name, args):
        children = [self._lift(a) for a in args]
        return self._wrap(self._build(Pointwise, {"name": name}, children))


_CONDITION_OPS = ("eq", "ne", "lt", "le", "gt", "ge", "and", "or")
_CORE = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}


def _options(function, node):
    """A call's operands, and its literal options such as axis=1, or None when
    the function takes no options or the call has none."""
    if (
        function is vector_sum
        or function is vector_size
        or isinstance(function, Reduction)
    ):
        count, names = 1, ("axis",)
    elif getattr(function, "options", ()):
        count, names = function.arity, function.options
    else:
        return None
    args, extra = node.args[:count], node.args[count:]
    if len(extra) > len(names):
        raise TypeError("too many arguments")
    found = dict(zip(names, extra, strict=False))
    last, named_last = getattr(function, "last", None), False
    for k in node.keywords:
        if last is not None and k.arg == last and len(args) == count - 1:
            args, named_last = [*args, k.value], True
            continue
        if k.arg not in names or k.arg in found:
            raise TypeError(f"unexpected argument {k.arg}")
        found[k.arg] = k.value
    if not found and not named_last and not isinstance(function, Reduction):
        return None
    return args, {k: ast.literal_eval(v) for k, v in found.items()}


def _static_int(node):
    """A composite's static parameter: a literal int in the source."""
    value = (
        ast.literal_eval(node) if isinstance(node, ast.Constant | ast.UnaryOp) else None
    )
    if type(value) is not int:
        raise ValueError("a static parameter takes a literal integer")
    return value


def _plain(index):
    """Whether a subscript has only nonnegative integers and computed indices."""
    parts = list(ast.walk(index))
    if any(isinstance(x, ast.Slice) for x in parts):
        return False
    return any(isinstance(x, ast.Name) for x in parts) or not any(
        isinstance(x, ast.List | ast.USub)
        or (isinstance(x, ast.Tuple) and x is not index)
        for x in parts
    )


def _update_call(node):
    """The parts of x.at[index].add(v), and None for other expressions."""
    match node:
        case ast.Call(
            func=ast.Attribute(
                value=ast.Subscript(
                    value=ast.Attribute(value=array, attr="at"), slice=index
                ),
                attr=name,
            ),
            args=[value],
            keywords=[],
        ) if name in UPDATES:
            return array, _axes_of(index), name, value
    return None


def _axes_of(index):
    """The indices of a subscript, one per axis."""
    return index.elts if isinstance(index, ast.Tuple) else [index]


def _literal_index(node):
    """An integer, a slice with literal bounds or a list of integers."""
    if not isinstance(node, ast.Slice):
        index = ast.literal_eval(node)
        chosen = index if isinstance(index, tuple | list) else (index,)
        if not chosen or any(type(k) is not int for k in chosen):
            raise ValueError("expected literal integer indices")
        return index if type(index) is int else tuple(index)
    parts = (node.lower, node.upper, node.step)
    bounds = [None if p is None else ast.literal_eval(p) for p in parts]
    if any(b is not None and type(b) is not int for b in bounds):
        raise ValueError("a slice takes literal integers")
    return slice(*bounds)


def _constant_call(name, args):
    """A registered function of constants inside a composite (arctan(1)), as a
    term rather than its float value."""
    node = ops.pointwise(name, tuple(Constant(a) for a in args))
    return _Recorded(node, _core_build, _core_binary, _CORE)


def _core_build(kind, parameters, children):
    """Build a core node directly, for composites in the source reader."""
    if kind is Constant:
        return Constant(parameters["value"])
    if kind is Binary and parameters["op"] in _CONDITION_OPS:
        return condition(parameters["op"], *children)
    if kind is Binary:
        return Binary(parameters["op"], *alike(*children))
    if kind is Unary:
        return Unary(parameters["op"], *children)
    if kind is Power:
        return Power(*children, parameters["exponent"])
    if kind is Pointwise:
        return ops.pointwise(parameters["name"], tuple(children))
    return kind(*children)


def _core_binary(op, children, table, unsupported):
    if type(op) not in table:
        raise ValueError(unsupported)
    return _core_build(Binary, {"op": table[type(op)]}, children)


def _loads(node, bound=frozenset()):
    """Names a statement or expression reads from the scope around it."""
    if isinstance(node, ast.Lambda | ast.FunctionDef):
        a = node.args
        inner = {p.arg for p in (*a.posonlyargs, *a.args)}
        body = node.body if isinstance(node, ast.FunctionDef) else [node.body]
        inner |= {n for stmt in body for n in _assigned(stmt)}
        for stmt in body:
            yield from _loads(stmt, bound | inner)
        return
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        if node.id not in bound:
            yield node
        return
    for child in ast.iter_child_nodes(node):
        yield from _loads(child, bound)


def _assigned(stmt):
    """Names a statement of a function's body binds."""
    if isinstance(stmt, ast.FunctionDef):
        return [stmt.name]
    if not isinstance(stmt, ast.Assign):
        return []
    return [n.id for t in stmt.targets for n in ast.walk(t) if isinstance(n, ast.Name)]


def _check_bound(names, body):
    """Reject a name that a function reads before assigning it: Python makes such
    a name local everywhere in that function, also when an outer scope has it."""
    pending = {name for stmt in body for name in _assigned(stmt)}.difference(names)
    for stmt in body:
        # A function can name itself, and a call that does so is rejected later.
        own = stmt.name if isinstance(stmt, ast.FunctionDef) else None
        for use in _loads(stmt):
            if use.id in pending and use.id != own:
                raise ValueError(f"unbound local {use.id} at line {use.lineno}")
        pending.difference_update(_assigned(stmt))


@dataclass(frozen=True, eq=False)
class _Closure:
    """A local function with the scope that defines it, where Python looks up
    the names it does not bind, at the time of the call. The outer function is
    the one whose globals and source it has."""

    node: ast.AST
    scope: ChainMap
    outer: object = None


def _function(node, env, outer=None):
    """The function an expression stands for, with the scope of its free names."""
    if isinstance(node, ast.Name) and isinstance(env.get(node.id), _Closure):
        return env[node.id]
    return _Closure(node, env, outer)


def _outside(fn):
    """An ordinary function defined outside the program, with its source."""
    try:
        source, node, _, _ = _parse(fn)
        if node.decorator_list:
            raise ValueError("it has a decorator")
    except (OSError, SyntaxError, ValueError) as error:
        raise ValueError(f"cannot read {fn.__name__}: {error}") from error
    # Python evaluated its annotations when it defined the function.
    node.returns = None
    for argument in (*node.args.posonlyargs, *node.args.args):
        argument.annotation = None
    return _Closure(node, ChainMap(), fn), source


def _local_call(node, env):
    """Whether this calls a lambda or a function defined inside the program."""
    return isinstance(node, ast.Call) and (
        isinstance(node.func, ast.Lambda)
        or isinstance(node.func, ast.Name)
        and isinstance(env.get(node.func.id), _Closure)
    )


def _passed(node, env, outer=None):
    """What an argument already stands for: a function, or a name's value."""
    if isinstance(node, ast.Lambda):
        _local(node)
        return _Closure(node, env, outer)
    return env.get(node.id) if isinstance(node, ast.Name) else None


def _call_arguments(node):
    """The arguments of a call of a local function."""
    if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
        raise ValueError(f"the call at line {node.lineno} takes positional inputs only")
    return node.args


def _named_lambda(stmt):
    """Whether a statement gives a lambda a name."""
    match stmt:
        case ast.Assign(targets=[ast.Name()], value=ast.Lambda()):
            return True
    return False


def _local(node):
    """Parameters, assignments and result of a lambda or a nested function."""
    a = node.args
    if a.vararg or a.kwarg or a.kwonlyargs or a.defaults:
        raise ValueError(f"function at line {node.lineno} takes positional inputs only")
    names = [p.arg for p in (*a.posonlyargs, *a.args)]
    # Python can evaluate the annotations when it defines the function.
    plain = ast.Name, ast.Attribute, ast.Constant, ast.Load
    for note in (
        *(p.annotation for p in (*a.posonlyargs, *a.args)),
        getattr(node, "returns", None),
    ):
        if note and not all(isinstance(x, plain) for x in ast.walk(note)):
            raise ValueError(f"unsupported annotation at line {node.lineno}")
    if isinstance(node, ast.Lambda):
        return names, [], node.body
    body = node.body[1:] if ast.get_docstring(node) is not None else node.body
    if node.decorator_list or not body or not isinstance(body[-1], ast.Return):
        raise ValueError(f"function at line {node.lineno} must end in a return")
    if body[-1].value is None:
        raise ValueError("expected a return value")
    _check_bound(names, body)
    return names, body[:-1], body[-1].value


def _length_call(node, env, target):
    """The argument of a call of the builtin len, and None for other expressions."""
    match node:
        case ast.Call(func=ast.Name(id="len") as func, args=[array], keywords=[]) if (
            "len" not in env and target(func) is None
        ):
            return array
    return None


def _integer(node, known):
    """A literal integer, where known gives the integers behind other names."""
    match node:
        case ast.Constant(value=value) if type(value) is int:
            return value
        case ast.UnaryOp(op=ast.USub(), operand=a):
            return -_integer(a, known)
        case ast.BinOp(left=a, op=ast.Add() | ast.Sub() | ast.Mult() as op, right=b):
            a, b = _integer(a, known), _integer(b, known)
            if isinstance(op, ast.Mult):
                return a * b
            return a + b if isinstance(op, ast.Add) else a - b
    value = known(node)
    if type(value) is not int:
        raise ValueError(f"expected a literal integer: {ast.unparse(node)}")
    return value


def _loop_arguments(node, count):
    """The arguments of a call of fori_loop or scan by position."""
    if node.keywords or len(node.args) != count:
        raise ValueError(f"the loop at line {node.lineno} takes {count} arguments")
    return node.args


def _vmap_call(node, resolve):
    """The function, axes and arguments of vmap(f, in_axes)(*args), or None."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Call):
        return None
    made = node.func
    if resolve(made.func) is not vmap:
        return None
    options = [*made.args[1:], *(k.value for k in made.keywords)]
    if (
        node.keywords
        or not made.args
        or len(options) > 1
        or any(k.arg != "in_axes" for k in made.keywords)
        or any(isinstance(a, ast.Starred) for a in node.args)
    ):
        raise ValueError(f"vmap at line {node.lineno} takes a function and in_axes")
    in_axes = ast.literal_eval(options[0]) if options else 0
    return made.args[0], mapped_axes(in_axes, len(node.args)), node.args


def _literal_int(node):
    known = isinstance(node, ast.Constant) and type(node.value) is int
    return node.value if known else None


def _form(value):
    """The nesting of a tuple of values."""
    return tuple(map(_form, value)) if isinstance(value, tuple) else value is None


def _lacks_value(value) -> bool:
    """Whether this is None or a tuple with a None somewhere inside."""
    if isinstance(value, tuple):
        return not value or any(map(_lacks_value, value))
    return value is None


_UNSET = object()  # What a deleted name of an enclosing function stands for.


def _enclosing(fn):
    """The names a function has from those around it."""
    found = {}
    for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=True):
        try:
            found[name] = cell.cell_contents
        except ValueError:
            found[name] = _UNSET
    return found


class _Constants(ast.NodeTransformer):
    """Write out the numbers that names from outside the function stand for."""

    def __init__(self, free, names):
        self.free = set(map(id, free))
        self.names = names

    def lookup(self, node):
        if isinstance(node, ast.Name) and id(node) in self.free:
            return self.names.get(node.id)
        if isinstance(node, ast.Attribute):
            owner = self.lookup(node.value)
            if type(owner) is ModuleType:
                return vars(owner).get(node.attr)
        return None

    def visit_Name(self, node):
        value = self.lookup(node)
        if type(value) is not int and (
            type(value) not in (float, complex) or not cmath.isfinite(value)
        ):
            return self.generic_visit(node)
        if type(value) is not complex and value < 0:
            # As the parser reads a negative number.
            written = ast.UnaryOp(ast.USub(), ast.Constant(-value))
        else:
            written = ast.Constant(value)
        return ast.fix_missing_locations(ast.copy_location(written, node))

    visit_Attribute = visit_Name


def _parse(fn):
    """The source, syntax tree, inputs and body of a function. Names of numbers
    outside it are replaced by the numbers that they stand for now."""
    if hasattr(fn, "__wrapped__"):
        raise ValueError("wrapped functions are unsupported")
    source = textwrap.dedent(inspect.getsource(fn))
    nodes = ast.parse(source).body
    if (
        len(nodes) != 1
        or not isinstance(nodes[0], ast.FunctionDef)
        or nodes[0].name != fn.__name__
    ):
        raise ValueError("expected a source-backed function")
    node = nodes[0]
    args = node.args
    decorators = node.decorator_list
    if len(decorators) == 2:
        # During @ax.jit decoration the inner implementation is still a plain
        # function. Only the known outer JIT decorator may be skipped.
        import axiom

        outer = decorators[0]
        outer = outer.func if isinstance(outer, ast.Call) else outer
        if (
            isinstance(outer, ast.Attribute)
            and outer.attr == "jit"
            and isinstance(outer.value, ast.Name)
            and fn.__globals__.get(outer.value.id) is axiom
        ) or (
            isinstance(outer, ast.Name) and fn.__globals__.get(outer.id) is axiom.jit
        ):
            decorators = decorators[1:]
    if (
        args.kwonlyargs
        or args.vararg
        or args.kwarg
        or args.defaults
        or len(decorators) > 1
    ):
        raise ValueError(
            "expected positional inputs without defaults or extra decorators"
        )
    body = node.body[1:] if ast.get_docstring(node) is not None else node.body
    if not body or not isinstance(body[-1], ast.Return):
        raise ValueError("expected a final return")
    names = [a.arg for a in args.posonlyargs + args.args]
    for n in ast.walk(node):
        # Python renames such a name in a class, which the source does not show.
        name = next((getattr(n, k) for k in ("id", "attr", "arg") if hasattr(n, k)), "")
        name = name or ""
        if name.startswith("__") and not name.endswith("__"):
            raise ValueError(f"unsupported private name {name} at line {n.lineno}")
    # Python scopes assignments across the entire function. In particular,
    # getclosurevars on 3.11 can report a global via an unrelated attribute
    # of the same name, even though the call itself uses an unbound local.
    _check_bound(names, body)
    around = ChainMap(_enclosing(fn), fn.__globals__)
    node.body = body
    _Constants(list(_loads(node)), around).visit(ast.Module(body, []))
    return source, node, names, body


def program(fn):
    """Shared source validation for array lowering."""
    _, _, names, body = _parse(fn)
    return names, body


@dataclass(frozen=True)
class Span:
    source_id: str
    start_line: int
    start_col: int
    end_line: int
    end_col: int


@dataclass(frozen=True)
class SourceTree:
    expr: Expr
    # Child indices identify occurrences, including two uses of the same variable.
    spans: tuple[tuple[tuple[int, ...], Span], ...]


_ARITH = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}
_CMP = {
    ast.Eq: "eq",
    ast.NotEq: "ne",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "lt",
    ast.GtE: "le",
}


def from_source(fn, parameters: tuple[Var, ...]) -> Program:
    """Build a closed program without executing Python."""
    return Program(parameters, lower(fn, parameters))


def outputs_from_source(fn, parameters: tuple[Var, ...]) -> Program:
    """As from_source, for a function that can also return a tuple of values and
    call ordinary Python functions, which are read from their source too."""
    return Program(parameters, _read(fn, parameters, None, several=True).expr)


def lower(fn, parameters: tuple[Var, ...]) -> Expr:
    """Translate positional real arguments, preserving strict evaluation order."""
    return lower_with_spans(fn, parameters).expr


def lower_with_spans(fn, parameters: tuple[Var, ...]) -> SourceTree:
    return _read(fn, parameters, None)


# The decorated functions whose source is being read inside another's.
_reading = ContextVar("axiom_reading", default=())


def _ours(function) -> bool:
    """Whether Axiom defines this function."""
    return getattr(function, "__module__", None) is not None and (
        function.__module__.partition(".")[0] == __name__.partition(".")[0]
    )


def _declared(function) -> bool:
    """Whether this is an @ax.spec or @ax.implements function."""
    return inspect.isfunction(function) and (
        getattr(function, "__axiom_spec__", False)
        or hasattr(function, "__axiom_impl__")
    )


def lower_calls(fn, parameters, on_call) -> Expr:
    """Let a verifier resolve direct unary calls and retain their strict inputs."""
    return _read(fn, parameters, on_call).expr


def _read(fn, parameters, on_call, several=False) -> SourceTree:
    source, _, names, body = _parse(fn)
    if any(
        not isinstance(p, Var)
        or (
            p.sort not in NUMBERS and not mappable(p.sort)
            if on_call is None
            else p.sort is not REAL
        )
        for p in parameters
    ):
        raise TypeError("unsupported parameter sort")
    if len(set(parameters)) != len(parameters):
        raise ValueError("parameters must have distinct identities")
    env = ChainMap(dict(zip(names, parameters, strict=True)))
    # The function whose source is being read: fn, or one that it calls.
    outer = fn
    source_ids = {fn: sha256(source.encode()).hexdigest()}
    scopes, helpers = {}, {}
    spans = []

    def mark(node, path):
        spans.append(
            (
                path,
                Span(
                    source_ids[outer],
                    node.lineno,
                    node.col_offset,
                    node.end_lineno,
                    node.end_col_offset,
                ),
            )
        )

    def target(func):
        # Resolve by identity without executing arbitrary attribute lookups.
        # getclosurevars omits globals used only inside a lambda, as in cond.
        if outer not in scopes:
            scopes[outer] = ChainMap(_enclosing(outer), outer.__globals__)
        match func:
            case ast.Name(id=name) if name not in env:
                return scopes[outer].get(name)
            case ast.Attribute(value=value, attr=attr):
                owner = target(value)
                if ops.public_namespace(owner):
                    return vars(owner).get(attr)
        return None

    def member(node):
        """What a name from outside stands for, also in an imported module."""
        if isinstance(node, ast.Attribute):
            owner = member(node.value)
            if type(owner) is ModuleType:
                return vars(owner).get(node.attr)
        return target(node)

    def helper(node):
        """The ordinary Python function from outside that a name stands for."""
        if not several or isinstance(node, ast.Name) and node.id in env:
            return None
        found = member(node)
        if not inspect.isfunction(found) or _ours(found) or _declared(found):
            return None
        if found not in helpers:
            helpers[found], text = _outside(found)
            source_ids[found] = sha256(text.encode()).hexdigest()
        return helpers[found]

    def is_call(node):
        """Whether this calls a local function or one from outside."""
        return _local_call(node, env) or (
            isinstance(node, ast.Call) and helper(node.func) is not None
        )

    def is_sum(func):
        return target(func) is vector_sum

    def branch(node, operands, path):
        """The body of a function given to cond, applied to the operands."""
        bound, value = apply(node, operands, path)
        return closed(bound, scalar(value, node))

    def closed(bound, value):
        for var, bind in reversed(bound):
            value = Let(var, bind, value)
        return value

    def inlined(function, operands, node):
        """The body of a decorated function, read from its own source."""
        if function in _reading.get():
            raise ValueError(f"recursive call at line {node.lineno}")
        values = [scalar(e, node) for e in operands]
        inputs = tuple(Var("arg", v.sort) for v in values)
        token = _reading.set((*_reading.get(), function))
        try:
            body = _read(function, inputs, None).expr
        finally:
            _reading.reset(token)
        return list(zip(inputs, values, strict=True)), body

    def apply(node, operands, path, decorated=False, last=()):
        """Assignments and result of a function applied to these operands."""
        nonlocal env, outer
        statements = []
        known = helper(node)
        function = known or _function(node, env, outer)
        node = function.node
        label = known.outer.__name__ if known else f"function at line {node.lineno}"
        if isinstance(node, ast.Lambda | ast.FunctionDef):
            names, statements, body = _local(node)
        elif decorated and _declared(target(node)):
            return inlined(target(node), operands, node)
        elif _ours(target(node)) or (
            isinstance(node, ast.Call) and target(node.func) is vmap
        ):
            # A function by name, such as anp.log, or another vmap.
            names = [f"operand {k}" for k in range(len(operands))]
            args = [ast.copy_location(ast.Name(n, ast.Load()), node) for n in names]
            body = ast.copy_location(ast.Call(node, args, []), node)
        else:
            raise ValueError(
                f"the function at line {node.lineno} must be a lambda, a local function"
                + (", decorated with @ax.spec or @ax.implements," if decorated else "")
                + " or an Axiom function"
            )
        if len(names) != len(operands):
            raise ValueError(f"{label} expects {len(names)} operands")
        if node in active:
            raise ValueError(f"recursive call: {label}")
        saved = env, outer
        env = function.scope.new_child(dict(zip(names, operands)))
        outer = function.outer
        active.append(node)
        try:
            bound = []
            for stmt in statements:
                path += assign(stmt, bound, path)
            return bound, outcome(body, bound, path, last)
        except (TypeError, ValueError) as error:
            if outer is saved[1]:
                raise
            # The line in the message is one of this function.
            kind = ValueError if isinstance(error, ValueError) else TypeError
            raise kind(f"{outer.__name__}: {error}") from error
        finally:
            active.pop()
            env, outer = saved

    def outcome(node, bound, path, last=()):
        """An expression's value, where a call of a local function adds the
        assignments it makes to those before it. The value is at path + last."""
        if on_call is not None or not is_call(node):
            return evaluate(node, path + last)
        before, operands = len(bound), []
        for arg in _call_arguments(node):
            value = _passed(arg, env, outer)
            if value is None:
                value = helper(arg)
            if value is None:
                at = path + (1,) * (len(bound) - before)
                value = outcome(arg, bound, at, (0,))
                if not all(isinstance(e, Var) for e in leaves(value)):
                    value = fresh_names("operand", value, arg, bound)
            operands.append(value)
        path += (1,) * (len(bound) - before)
        more, value = apply(node.func, operands, path, last=last)
        bound += more
        return value

    def fresh_names(name, value, node, bound):
        """Bind each part of a value, so it is computed once."""
        fresh = []
        for leaf in leaves(value):
            if type(leaf) is int:
                fresh.append(leaf)
                continue
            part = scalar(leaf, node)
            var = Var(name, part.sort)
            bound.append((var, part))
            fresh.append(var)
            if isinstance(part, Length):
                lengths[var] = part
            elif part in lengths:
                lengths[var] = lengths[part]
            if (k := _literal_int(node)) is not None:
                literals[var] = k
            elif part in literals:
                literals[var] = literals[part]
        return rebuilt(value, iter(fresh))

    def scalar(value, node):
        """One value, where a loop index is a real number."""
        if type(value) is int:
            return Constant(value)
        if not isinstance(value, Expr):
            raise TypeError(
                f"expected one value at line {node.lineno}: {ast.unparse(node)}"
            )
        return Unary("real", value) if isinstance(value.sort, Below) else value

    def leaves(value):
        if isinstance(value, tuple):
            return [leaf for item in value for leaf in leaves(item)]
        return [] if value is None else [value]

    def rebuilt(value, fresh):
        """The same tuples with other leaves, taken in order."""
        if isinstance(value, tuple):
            return tuple(rebuilt(item, fresh) for item in value)
        return None if value is None else next(fresh)

    def evaluate(node, path):
        """An expression, or nested tuples of them from loops and displays."""
        if on_call is None:
            match node:
                case ast.Name(id=name) if name in env:
                    if not isinstance(env[name], Expr):
                        return env[name]
                case ast.Constant(value=None):
                    return None
                case ast.Tuple(elts=items):
                    return tuple(evaluate(x, path + (k,)) for k, x in enumerate(items))
                case ast.Call(func=func) if target(func) is fori_loop:
                    return counted(node, path)
                case ast.Call(func=func) if target(func) is scan:
                    return scanned(node, path)
                case ast.Call(func=func) if target(func) is while_loop:
                    return repeated(node, path)
                case ast.Call(func=ast.Call()) if _vmap_call(node, target):
                    return mapped(node, path)
                case ast.Call() if is_call(node):
                    bound = []
                    value = outcome(node, bound, path)
                    if not bound:
                        return value
                    if not leaves(value):
                        raise ValueError(f"no value at line {node.lineno}")
                    fresh = (closed(bound, scalar(e, node)) for e in leaves(value))
                    return rebuilt(value, fresh)
                case ast.Subscript(value=ast.Attribute(attr="shape")):
                    pass
                case ast.Subscript(value=value, slice=index):
                    whole = evaluate(value, path + (0,))
                    if isinstance(whole, tuple):
                        k = _integer(index, integer)
                        if not 0 <= k < len(whole):
                            raise ValueError("expected an in-bounds literal index")
                        rest = leaves(whole[:k] + whole[k + 1 :])
                        chosen = leaves(whole[k])
                        if rest and not chosen:
                            raise ValueError(f"no value at line {node.lineno}")
                        # The other results are computed too.
                        rest = [scalar(e, node) for e in rest if type(e) is not int]
                        if rest:
                            chosen[0] = scalar(chosen[0], node)
                        for other in reversed(rest):
                            chosen[0] = Let(Var("unused", other.sort), other, chosen[0])
                        return rebuilt(whole[k], iter(chosen))
                    indices = tuple(entry_index(k, node) for k in _axes_of(index))
                    return read_entry(core(scalar(whole, value)), indices).pair
        return read(node, path)

    def core(expr):
        return _Recorded(expr, _core_build, _core_binary, _CORE)

    def entry_index(k, node):
        """The index of a loop, a literal integer or a slice."""
        at = env.get(k.id) if isinstance(k, ast.Name) else None
        if isinstance(at, Var) and isinstance(at.sort, Below):
            return at
        literal = integer(k)
        if type(literal) is int:
            return literal
        try:
            found = _literal_index(k)
        except ValueError:
            found = None
        if type(found) is int or isinstance(found, slice):
            return found
        raise ValueError(
            f"unsupported index at line {node.lineno}: {ast.unparse(node)}"
        )

    def integer(node):
        if not isinstance(node, ast.Name):
            return None
        value = env.get(node.id)
        return literals.get(value) if isinstance(value, Var) else value

    def length_of(node, path):
        """The length of an axis this expression stands for, or None."""
        match node:
            case ast.Name(id=name) if isinstance(env.get(name), Var):
                return lengths.get(env[name])
            case ast.Subscript(
                value=ast.Attribute(value=arg, attr="shape"), slice=index
            ):
                array, axis = read(arg, path), _integer(index, integer)
                axes = len(shape_of(array.sort))
                if not -axes <= axis < axes:
                    raise ValueError(f"the array has no axis {axis}")
                return Length(array, axis % axes)
            case ast.Call(func=func, args=[arg], keywords=[]) if (
                target(func) is vector_size
                or _length_call(node, env, target) is not None
            ):
                array = read(arg, path)
                if target(func) is vector_size and isinstance(
                    array.sort, Matrix | Stack
                ):
                    return None
                return Length(array)
        return None

    def recorded_value(value):
        """An operand of a composite, which may use what a name for a length is."""
        length = lengths.get(value) if isinstance(value, Var) else None
        return _Recorded(value, _core_build, _core_binary, _CORE, length)

    def counted(node, path):
        lower, upper, body, init = _loop_arguments(node, 4)
        if is_call(body):
            # A loop without steps would not read it.
            raise ValueError(f"the loop's body at line {node.lineno} is a call")
        start = evaluate(init, path + (1,))
        if isinstance(upper, ast.Name) and isinstance(env.get(upper.id), Var):
            index = env[upper.id]
            inner = isinstance(index.sort, Below)
            stop = index if inner else length_of(upper, path + (0,))
        else:
            stop = length_of(upper, path + (0,))
        if stop is None:
            state, bound = start, []
            steps = literal_steps(_integer(lower, integer), _integer(upper, integer))
            for i in steps:
                more, state = apply(body, (i, held(state, bound, body)), path + (2,))
                bound += more
            if bound and not leaves(state):
                raise ValueError(f"the loop at line {node.lineno} carries no value")
            fresh = (closed(bound, scalar(e, body)) for e in leaves(state))
            return rebuilt(state, fresh)
        if _integer(lower, integer) != 0:
            raise ValueError("a loop over a vector's length starts at 0")

        def step(index, state):
            bound, value = apply(body, (index, state), path + (2,))
            return bound, value, None

        return loop(stop, start, step, body)[0]

    def held(state, bound, node):
        """Bind each part of a state, so a step computes it once."""
        fresh = []
        for value in leaves(state):
            value = scalar(value, node)
            var = Var("state", value.sort)
            bound.append((var, value))
            fresh.append(var)
        return rebuilt(state, iter(fresh))

    def scanned(node, path):
        body, init, xs = _loop_arguments(node, 3)
        start = evaluate(init, path + (1,))
        arrays = evaluate(xs, path + (0,))
        given = leaves(arrays)
        if not given or any(
            not isinstance(a, Expr) or not named(a.sort) for a in given
        ):
            raise TypeError("scan runs over arrays with named sizes")
        temps = [Var("xs", a.sort) for a in given]
        around = list(zip(temps, given, strict=True))

        def step(index, state):
            entries = rebuilt(arrays, iter([At(t, index) for t in temps]))
            bound, result = apply(body, (state, entries), path + (2,))
            if not isinstance(result, tuple) or len(result) != 2:
                raise ValueError(f"scan at line {node.lineno} returns (carry, output)")
            return bound, *result

        results = loop(Length(temps[0]), start, step, body)
        fresh = (closed(around, e) for e in leaves(results))
        return rebuilt(results, fresh)

    def mapped(node, path):
        """The results of vmap: one step per row, none of which uses another."""
        function, axes, args = _vmap_call(node, target)
        given = [read(a, path + (k + 1,)) for k, a in enumerate(args)]
        check_mapped([a.sort for a in given], axes)
        # Columns are the rows of the transpose.
        given = [
            Transpose(a) if axis == 1 else a
            for a, axis in zip(given, axes, strict=True)
        ]
        temps = [Var("xs", a.sort) for a in given]
        first = next(t for t, k in zip(temps, axes, strict=True) if k is not None)
        stop = Length(first)
        index = Var("i", loop_index(stop))
        operands = [
            t if axis is None else At(t, index)
            for t, axis in zip(temps, axes, strict=True)
        ]
        bound, y = apply(function, operands, path + (0,), decorated=True)
        if _lacks_value(y):
            raise ValueError(f"vmap at line {node.lineno} has a part without a value")
        around = list(zip(temps, given, strict=True))
        fresh = [
            closed(around, rows_of(index, stop, closed(bound, scalar(e, node))))
            for e in leaves(y)
        ]
        return rebuilt(y, iter(fresh))

    def loop(stop, start, body, node):
        """The final state and the outputs per step."""
        init = tuple(scalar(e, node) for e in leaves(start))
        check_states(init)
        index = Var("i", loop_index(stop))
        states = tuple(Var(f"s{k}", e.sort) for k, e in enumerate(init))
        bound, value, y = body(index, rebuilt(start, iter(states)))
        if _form(value) != _form(start):
            raise ValueError(f"the step at line {node.lineno} changes the state's form")
        results = tuple(scalar(e, node) for e in leaves(value))
        step = closed(bound, results[0] if len(results) == 1 else Tuple(results))
        outputs = [closed(bound, scalar(e, node)) for e in leaves(y)]
        check_outputs(outputs)
        final = [Loop(index, states, stop, init, step, s) for s in states]
        each = [Loop(index, states, stop, init, step, e, True) for e in outputs]
        return rebuilt(start, iter(final)), rebuilt(y, iter(each))

    def repeated(node, path):
        test, body, init = _loop_arguments(node, 3)
        start = evaluate(init, path + (1,))
        starts = tuple(scalar(e, node) for e in leaves(start))
        check_states(starts)
        states = tuple(Var(f"s{k}", e.sort) for k, e in enumerate(starts))
        held = rebuilt(start, iter(states))
        condition = branch(test, (held,), path + (0,))
        bound, value = apply(body, (held,), path + (2,))
        if _form(value) != _form(start):
            raise ValueError(f"the step at line {node.lineno} changes the state's form")
        results = tuple(scalar(e, node) for e in leaves(value))
        step = closed(bound, results[0] if len(results) == 1 else Tuple(results))
        final = [While(states, condition, starts, step, s) for s in states]
        return rebuilt(start, iter(final))

    def assign(stmt, bound, path):
        """Bind one statement's values, giving the path to what follows."""
        if isinstance(stmt, ast.FunctionDef) and on_call is None:
            _local(stmt)
            env[stmt.name] = _Closure(stmt, env, outer)
            return ()
        if _named_lambda(stmt) and on_call is None:
            _local(stmt.value)
            env[stmt.targets[0].id] = _Closure(stmt.value, env, outer)
            return ()
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            raise ValueError(f"expected a local assignment at line {stmt.lineno}")
        before = len(bound)
        value = outcome(stmt.value, bound, path, (0,))
        mark(stmt, path + (1,) * (len(bound) - before))

        def bind(node, value):
            if isinstance(node, ast.Tuple) and isinstance(value, tuple):
                for a, b in zip(node.elts, value, strict=True):
                    bind(a, b)
                return
            if not isinstance(node, ast.Name):
                raise ValueError(  # noqa: TRY004  The source is unsupported.
                    f"expected a local assignment at line {stmt.lineno}"
                )
            env[node.id] = fresh_names(node.id, value, stmt.value, bound)

        bind(stmt.targets[0], value)
        return (1,) * (len(bound) - before)

    def read(node, path):
        mark(node, path)
        match node:
            case ast.Name(id=name) if name in env:
                return scalar(env[name], node)
            case ast.Subscript(value=ast.Attribute(attr="shape")) if on_call is None:
                length = length_of(node, path + (0,))
                if length is None:
                    raise ValueError("expected a literal axis of shape")
                return length
            case ast.Call() if on_call is None and _update_call(node) is not None:
                array, index, name, new = _update_call(node)
                indices = tuple(entry_index(k, node) for k in index)
                values = read(array, path + (0,)), read(new, path + (1,))
                x, v = (Var("operand", e.sort) for e in values)
                result = update_entry(core(x), indices, name, core(v)).pair
                return Let(x, values[0], Let(v, values[1], result))
            case ast.Attribute(value=arg, attr="T") if on_call is None:
                return Transpose(read(arg, path + (0,)))
            case (
                ast.Attribute(value=arg, attr="real" | "imag" as name)
                | ast.Call(
                    func=ast.Attribute(value=arg, attr="conj" | "conjugate" as name),
                    args=[],
                    keywords=[],
                )
            ) if on_call is None:
                op = {"real": "real_part", "imag": "imag_part"}.get(name, "conj")
                return part_of(op, read(arg, path + (0,)))
            case ast.Call() | ast.Subscript() if on_call is None and (
                isinstance(node, ast.Subscript)
                or target(node.func) in (fori_loop, scan, while_loop)
                or _vmap_call(node, target)
                or is_call(node)
            ):
                return scalar(evaluate(node, path), node)
            case ast.Call(func=func) if (
                on_call is None and _options(target(func), node) is not None
            ):
                args, options = _options(target(func), node)
                recorded = [
                    recorded_value(read(a, path + (k,))) for k, a in enumerate(args)
                ]
                token = constant_calls.set(_constant_call)
                try:
                    return target(func)(*recorded, **options).pair
                finally:
                    constant_calls.reset(token)
            case ast.Call(func=ast.Name(id=name), args=[arg], keywords=[]) if (
                on_call is not None and name not in env
            ):
                scope = inspect.getclosurevars(fn)
                callee = scope.nonlocals.get(name, scope.globals.get(name))
                if not inspect.isfunction(callee):
                    raise ValueError("expected a direct function call")
                actual = read(arg, path + (0,))
                closed = actual
                for var, value in reversed(bindings):
                    closed = Let(var, value, closed)
                formal = Var("arg", actual.sort)
                return Let(formal, actual, on_call(callee, formal, closed))
            case ast.Call(func=func, args=[arg], keywords=[]) if (
                on_call is None and is_sum(func)
            ):
                return Unary("sum", read(arg, path + (0,)))
            case ast.Call(args=[arg]) if (
                on_call is None and _length_call(node, env, target) is not None
            ):
                return Length(read(arg, path + (0,)))
            case ast.Call(func=func, args=[arg], keywords=[]) if (
                on_call is None and target(func) is vector_size
            ):
                array = read(arg, path + (0,))
                if isinstance(array.sort, Matrix):
                    return Binary("mul", Length(array), Length(array, 1))
                if isinstance(array.sort, Stack):
                    raise TypeError("the size of a stack of matrices needs an axis")
                return Length(array)
            case ast.Call(func=func, args=args, keywords=[]) if (
                on_call is None and ops.composite(target(func)) is not None
            ):
                defined = ops.composite(target(func))
                recorded = [
                    _static_int(a)
                    if k in defined.static
                    else recorded_value(read(a, path + (k,)))
                    for k, a in enumerate(args)
                ]
                token = constant_calls.set(_constant_call)
                try:
                    result = ops.composite(target(func))(*recorded)
                finally:
                    constant_calls.reset(token)
                return result.pair if isinstance(result, _Recorded) else result
            case ast.Call(func=func, args=[pred, then, orelse, *args], keywords=[]) if (
                on_call is None and target(func) is cond
            ):
                chosen = read(pred, path + (0,))
                values = [read(a, path + (k,)) for k, a in enumerate(args, 3)]
                # Operands are evaluated once, whichever branch is selected.
                temps = tuple(Var("operand", v.sort) for v in values)
                result = Cond(
                    chosen,
                    branch(then, temps, path + (1,)),
                    branch(orelse, temps, path + (2,)),
                )
                for temp, value in reversed(tuple(zip(temps, values, strict=True))):
                    result = Let(temp, value, result)
                return result
            case ast.Call(func=func, args=args, keywords=[]) if on_call is None and any(
                target(func) is c for c in CONDITIONS
            ):
                recorded = [
                    _Recorded(read(a, path + (k,)), _core_build, _core_binary, _CORE)
                    for k, a in enumerate(args)
                ]
                return target(func)(*recorded).pair
            case ast.Call(func=func, args=args, keywords=[]) if (
                on_call is None and ops.of(target(func)) is not None
            ):
                function = ops.of(target(func))
                values = tuple(read(a, path + (k,)) for k, a in enumerate(args))
                if any(
                    v.sort not in (*NUMBERS, BOOL)
                    and not named(v.sort)
                    and not isinstance(v.sort, Mask)
                    for v in values
                ):
                    # Captured programs apply functions to scalars and named sizes.
                    raise TypeError(
                        f"{function.name} expects scalars or arrays with named sizes"
                    )
                return ops.pointwise(function.name, values)
            case ast.BinOp(left=a, op=ast.MatMult(), right=b):
                mark(node, path + (0,))
                left = read(a, path + (0, 0))
                right = read(b, path + (0, 1))
                if any(isinstance(x.sort, Matrix | Stack) for x in (left, right)):
                    return Binary("matmul", *alike(left, right))
                if not named(left.sort) or shape_of(right.sort) != shape_of(left.sort):
                    raise TypeError("dot product expects two symbolic vectors")
                return Unary("sum", Binary("mul", *alike(left, right)))
            case ast.Constant(value=value) if type(value) in (int, float) or (
                type(value) is complex and on_call is None
            ):
                return Constant(value)
            case ast.UnaryOp(op=ast.USub(), operand=child):
                return Unary("neg", read(child, path + (0,)))
            case ast.BinOp(left=a, op=ast.Pow(), right=ast.Constant(value=n)):
                base = read(a, path + (0,))
                if named(base.sort) and type(n) is int and n == 2:
                    temp = Var("base", base.sort)
                    mark(node, path + (1,))
                    mark(a, path + (1, 0))
                    mark(a, path + (1, 1))
                    return Let(temp, base, Binary("mul", temp, temp))
                if base.sort not in NUMBERS:
                    raise TypeError("expected a number as base and a natural exponent")
                return Power(base, n)
            case ast.BinOp(left=a, op=op, right=b) if type(op) in _ARITH:
                operands = read(a, path + (0,)), read(b, path + (1,))
                return Binary(_ARITH[type(op)], *alike(*operands))
            case ast.Compare(left=a, ops=[op], comparators=[b]) if type(op) in _CMP:
                if isinstance(op, (ast.Gt, ast.GtE)):
                    # Bind the left operand before reversing the comparison.
                    left = read(a, path + (0,))
                    temp = Var("left", left.sort)
                    mark(node, path + (1,))
                    right = read(b, path + (1, 0))
                    mark(a, path + (1, 1))
                    return Let(temp, left, condition(_CMP[type(op)], right, temp))
                return condition(
                    _CMP[type(op)], read(a, path + (0,)), read(b, path + (1,))
                )
            case ast.Compare(left=a, ops=links, comparators=rest) if all(
                type(op) in RELATIONS for op in links
            ):
                # 0 < x < 1 holds when each link does. Each term is read once.
                terms = [read(t, path + (k,)) for k, t in enumerate((a, *rest))]
                temps = [Var("term", t.sort) for t in terms]
                result = None
                for op, left, right in zip(links, temps, temps[1:], strict=False):
                    link = condition(RELATIONS[type(op)], left, right)
                    result = link if result is None else Binary("and", result, link)
                for temp, term in reversed(tuple(zip(temps, terms, strict=True))):
                    result = Let(temp, term, result)
                return result
            case ast.BoolOp(op=ast.And(), values=parts):
                # Python's and takes truth values, so vectors need & instead.
                result = read(parts[0], path + (0,))
                for k, part in enumerate(parts[1:], 1):
                    result = Binary("and", result, read(part, path + (k,)))
                return result
            case ast.BinOp(left=a, op=ast.BitAnd() | ast.BitOr() as op, right=b):
                return condition(
                    "and" if isinstance(op, ast.BitAnd) else "or",
                    read(a, path + (0,)),
                    read(b, path + (1,)),
                )
            case ast.UnaryOp(op=ast.Invert(), operand=child):
                return Unary("not", read(child, path + (0,)))
            case _:
                message = f"unsupported expression at line {node.lineno}: "
                message += ast.unparse(node)
                if (
                    isinstance(node, ast.Call)
                    and on_call is None
                    and inspect.isfunction(callee := target(node.func))
                    and not _ours(callee)
                    and not _declared(callee)
                ):
                    message += ". Define the function inside the program to call it"
                raise ValueError(message)

    bindings = []
    lengths, literals = {}, {}
    active = []  # The local functions whose calls are being read.
    path = ()
    for stmt in body[:-1]:
        path += assign(stmt, bindings, path)
    if body[-1].value is None:
        raise ValueError("expected a return value")
    if several or (on_call is None and is_call(body[-1].value)):
        result = outcome(body[-1].value, bindings, path)
    else:
        result = read(body[-1].value, path)
    if not several:
        result = scalar(result, body[-1].value)
    else:
        parts = result if isinstance(result, tuple) else (result,)
        if not parts or any(p is None or isinstance(p, tuple) for p in parts):
            raise ValueError("expected one result or a tuple of them")
        parts = tuple(scalar(p, body[-1]) for p in parts)
        result = Tuple(parts) if isinstance(result, tuple) else parts[0]
    for var, value in reversed(bindings):
        result = Let(var, value, result)
    return SourceTree(result, tuple(spans))


def lower_program(fn, params, body, values, ctx, predicate, operators):
    """Lower the array subset of ``fn`` while evaluating it on ``values``.

    Returns the value and a typed program. Each statement is bound by a strict
    ``Let``; later uses share the statement's node, so an interpreter
    evaluates it once and a discarded statement still runs.
    """
    # Report unsupported source before any evaluation, as a separate parse would.
    _walk(fn, params, body, predicate, operators, None, None)
    return _walk(fn, params, body, predicate, operators, values, ctx)


class _Parts(tuple):
    """Several values, such as a loop's states, unlike the pair of one value."""

    __slots__ = ()

    def leaves(self):
        for item in self:
            if isinstance(item, _Parts):
                yield from item.leaves()
            elif item is not None:
                yield item


def _walk(fn, params, body, predicate, operators, values, ctx):
    dry = ctx is None
    if not dry and len(values) != len(params):
        raise TypeError("wrong number of arguments")
    inputs = (
        ()
        if dry
        else tuple(
            Var(name, value_sort(v)) for name, v in zip(params, values, strict=True)
        )
    )
    env = ChainMap(
        dict.fromkeys(params, (None, None))
        if dry
        else {p: (x, v) for p, x, v in zip(params, inputs, values, strict=True)}
    )
    # getclosurevars omits globals used only inside a local function.
    bindings = {**fn.__globals__, **_enclosing(fn)}
    statements = []
    from .. import ops

    allowed = operators or (
        "sum",
        "size",
        "fori_loop",
        "scan",
        "vmap",
        *SHAPINGS,
        *REDUCTIONS,
        *ops.public_parts(),
    )

    def resolve(node):
        if isinstance(node, ast.Name) and node.id not in env:
            return bindings.get(node.id)
        if isinstance(node, ast.Attribute) and node.attr in allowed:
            owner = resolve(node.value)
            if ops.public_namespace(owner):
                return vars(owner).get(node.attr)
        return None

    def build(kind, parameters, children):
        """Evaluate first, so failures keep the interpreter's diagnostics."""
        if dry:
            return None, None
        nodes = tuple(n for n, _ in children)
        value = step(kind, parameters, tuple(v for _, v in children), ctx)
        if kind is Apply:
            node = Apply(parameters["function"], nodes, value_sort(value))
        elif kind is Constant:
            node = Constant(parameters["value"])
        elif kind in (Binary, Unary):
            node = kind(parameters["op"], *nodes)
        elif kind is Pointwise:
            node = Pointwise(parameters["name"], nodes)
        elif kind is Power:
            node = Power(*nodes, parameters["exponent"])
        elif kind is Index:
            node = Index(*nodes, parameters["index"])
        elif kind is Tuple:
            node = Tuple(nodes)
        elif kind is Rearrange:
            node = Rearrange(nodes, parameters["entries"], parameters["shape"])
        else:
            node = kind(*nodes)
        return node, value

    def binary(op, children, table, unsupported):
        # Like the interpreter, reject an unknown operator only when evaluating it.
        if type(op) not in table:
            if dry:
                return None, None
            raise ValueError(unsupported)
        return build(Binary, {"op": table[type(op)]}, children)

    conditions = set()
    active = []  # The local functions whose calls are being read.

    def rearrange(n, function):
        """Array arguments are expressions, and the others are literals."""
        if operators:
            raise TypeError(f"{function.name} is not an operator")
        if any(k.arg is None for k in n.keywords):
            raise ValueError("expected named arguments")
        keywords = {k.arg: ast.literal_eval(k.value) for k in n.keywords}
        given = list(n.args)
        if function.arrays == "many" and given:
            if not isinstance(given[0], ast.Tuple | ast.List):
                raise ValueError(f"{function.name} expects a literal tuple of arrays")
            given[0] = tuple(given[0].elts)
        arrays, literals = function.split(tuple(given), keywords)
        literals = {
            k: ast.literal_eval(v) if isinstance(v, ast.AST) else v
            for k, v in literals.items()
        }
        values = [emit(a) for a in arrays]
        if dry:
            return None, None
        recorded = [_Recorded(v, build, binary, ARITHMETIC) for v in values]
        return record(
            lambda *xs: function.apply(xs, literals), recorded, function.combine
        ).pair

    def integer(n):
        """The integers a loop with a literal count can use."""
        if isinstance(n, ast.Name):
            k = env.get(("literal", n.id))
            return env.get(n.id) if k is None else k
        array = None
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Attribute):
            if n.value.attr == "shape":
                array, axis = n.value.value, _integer(n.slice, integer)
        elif _length_call(n, env, resolve) is not None:
            array, axis = n.args[0], 0
        elif isinstance(n, ast.Call) and resolve(n.func) is vector_size:
            args, options = _options(vector_size, n) or (n.args, {})
            if len(args) == 1:
                array, axis = args[0], options.get("axis")
        if array is None:
            return None
        found = emit(array)
        if not isinstance(array, ast.Name):
            # Only its shape is used, but it was computed.
            keep("sized", found)
        if dry:
            return 1
        node, _ = found
        shape = shape_of(node.sort)
        if axis is None and all(type(d) is int for d in shape):
            return math.prod(shape)
        if (
            type(axis) is not int
            or not -len(shape) <= axis < len(shape)
            or type(shape[axis]) is not int
        ):
            raise ValueError("a loop here needs a literal count")
        return shape[axis]

    def called(n):
        """The result of a call of a local function."""
        operands, literals = [], []
        for arg in _call_arguments(n):
            value = _passed(arg, env)
            if value is None:
                value = evaluate(arg)
                keep("operand", value)
            operands.append(value)
            literals.append(
                env.get(("literal", arg.id))
                if isinstance(arg, ast.Name)
                else _literal_int(arg)
            )
        return apply(n.func, operands, literals)

    def scope_of(names, values, literals=()):
        """Values by name, with the integer for a name that stands for a literal."""
        known = dict.fromkeys(("literal", name) for name in names)
        known.update(zip((("literal", name) for name in names), literals, strict=False))
        return {**dict(zip(names, values, strict=True)), **known}

    def apply(n, operands, literals=()):
        nonlocal env
        function = _function(n, env)
        if not isinstance(function.node, ast.Lambda | ast.FunctionDef):
            raise TypeError("a loop's body is a lambda or a local function")
        names, assignments, result = _local(function.node)
        line = function.node.lineno
        if len(names) != len(operands):
            raise ValueError(f"function at line {line} expects {len(names)} operands")
        if function.node in active:
            raise ValueError(f"recursive call of the function at line {line}")
        saved = env
        env = function.scope.new_child(scope_of(names, operands, literals))
        active.append(function.node)
        try:
            for stmt in assignments:
                assign(stmt)
            return evaluate(result)
        finally:
            active.pop()
            env = saved

    def apply_any(n, operands):
        """As apply, also for a function called by its name."""
        nonlocal env
        if isinstance(_function(n, env).node, ast.Lambda | ast.FunctionDef):
            return apply(n, operands)
        names = [f"operand {k}" for k in range(len(operands))]
        call = ast.Call(n, [ast.Name(x, ast.Load()) for x in names], [])
        saved, env = env, env.new_child(dict(zip(names, operands)))
        try:
            return emit(ast.fix_missing_locations(ast.copy_location(call, n)))
        finally:
            env = saved

    def evaluate(n):
        """A value, or nested _Parts of them from loops and displays."""
        if operators:
            return emit(n)
        if isinstance(n, ast.Name) and isinstance(env.get(n.id), _Parts):
            return env[n.id]
        if isinstance(n, ast.Constant) and n.value is None:
            return None
        if isinstance(n, ast.Tuple):
            return _Parts(map(evaluate, n.elts))
        if isinstance(n, ast.Call) and resolve(n.func) is fori_loop:
            lower, upper, body, init = _loop_arguments(n, 4)
            state = evaluate(init)
            keep("state", state)
            if dry:
                # The counts can be unknown, so read the body once.
                return apply(body, (_literal_int(lower) or 0, state))
            steps = (_integer(lower, integer), _integer(upper, integer))
            for i in literal_steps(*steps):
                state = apply(body, (i, state))
                # The next step need not use it, but it was computed.
                keep("state", state)
            return state
        if isinstance(n, ast.Call) and resolve(n.func) is scan:
            body, init, xs = _loop_arguments(n, 3)
            state, array = evaluate(init), evaluate(xs)
            if isinstance(array, _Parts):
                raise ValueError("scan here runs over one array of fixed size")
            keep("state", state)
            keep("xs", array)
            if dry:
                return apply(body, (state, (None, None)))
            count = shape_of(array[0].sort)[:1]
            if not count or type(count[0]) is not int:
                raise ValueError("a loop here needs a literal count")
            outputs = []
            for i in range(count[0]):
                entry = build(Index, {"index": i}, [array])
                result = apply(body, (state, entry))
                if not isinstance(result, _Parts) or len(result) != 2:
                    raise ValueError("a scan's body returns (carry, output)")
                keep("state", result)
                state, y = result
                outputs.append(y)
            return _Parts((state, stacked(outputs)))
        if _local_call(n, env):
            return called(n)
        if (call := _vmap_call(n, resolve)) is not None:
            function, axes, args = call
            given = [emit(a) for a in args]
            for a in given:
                keep("xs", a)
            if dry:
                return apply_any(function, [(None, None)] * len(given))
            shapes = [shape_of(a[0].sort) for a in given]
            sizes = {
                s[axis] if axis < len(s) else None
                for s, axis in zip(shapes, axes, strict=True)
                if axis is not None
            }
            if len(sizes) != 1 or type(count := sizes.pop()) is not int:
                raise ValueError("vmap needs arrays with the same number of rows")
            given = [
                build(Transpose, {}, [a]) if axis == 1 else a
                for a, axis in zip(given, axes, strict=True)
            ]
            outputs = []
            for i in range(count):
                rows = [
                    a if axis is None else build(Index, {"index": i}, [a])
                    for a, axis in zip(given, axes, strict=True)
                ]
                outputs.append(apply_any(function, rows))
                keep("row", outputs[-1])
            return stacked(outputs)
        if isinstance(n, ast.Subscript) and (
            isinstance(n.value, ast.Name) or compound(n.value)
        ):
            named = isinstance(n.value, ast.Name)
            whole = env.get(n.value.id) if named else evaluate(n.value)
            if whole is None and not named:
                raise ValueError(f"no value at line {n.lineno}")
            if not named and isinstance(whole, tuple) and not isinstance(whole, _Parts):
                return entry_of_value(whole, n)
            if isinstance(whole, _Parts):
                k = _integer(n.slice, integer)
                if not 0 <= k < len(whole):
                    raise ValueError("expected an in-bounds literal index")
                if isinstance(n.value, ast.Call):
                    # The other results are computed too.
                    keep("unused", whole)
                return whole[k]
        return emit(n)

    def entry_of_value(whole, n):
        """An index into an array that a call or a loop gives."""
        nonlocal env
        array = ast.copy_location(ast.Name("operand 0", ast.Load()), n)
        saved, env = env, env.new_child({array.id: whole})
        try:
            return emit(ast.copy_location(ast.Subscript(array, n.slice, n.ctx), n))
        finally:
            env = saved

    def stacked(outputs):
        """The outputs of all steps as one vector, or as one per part."""
        if outputs[0] is None:
            return None
        if isinstance(outputs[0], _Parts):
            return _Parts(map(stacked, zip(*outputs, strict=True)))
        # Each output is one entry, or a row of them.
        row = shape_of(outputs[0][0].sort)
        size = math.prod(row)
        entries = tuple((k, j) for k in range(len(outputs)) for j in range(size))
        shape = (len(outputs), *row)
        return build(Rearrange, {"entries": entries, "shape": shape}, list(outputs))

    def keep(name, value):
        """Bind these values, so a program computes them even if unused."""
        for leaf in value.leaves() if isinstance(value, _Parts) else [value]:
            if leaf is not None and type(leaf) is not int:
                statements.append((name, leaf))

    def assign(stmt):
        if isinstance(stmt, ast.FunctionDef) and not operators:
            _local(stmt)
            env.update(scope_of([stmt.name], [_Closure(stmt, env)]))
            return
        if _named_lambda(stmt) and not operators:
            _local(stmt.value)
            env.update(scope_of([stmt.targets[0].id], [_Closure(stmt.value, env)]))
            return
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            raise ValueError("expected straight-line local assignments")

        def bind(target, value):
            if isinstance(target, ast.Tuple) and not operators:
                if dry and not isinstance(value, _Parts):
                    value = _Parts([(None, None)] * len(target.elts))
                if not isinstance(value, _Parts):
                    raise ValueError("expected a tuple of values")
                for a, b in zip(target.elts, value, strict=True):
                    bind(a, b)
                return
            if not isinstance(target, ast.Name):
                raise ValueError(  # noqa: TRY004  The source is unsupported.
                    "expected straight-line local assignments"
                )
            env.update(scope_of([target.id], [value], [_literal_int(stmt.value)]))
            keep(target.id, value)

        bind(stmt.targets[0], evaluate(stmt.value))

    def with_constants(function, recorded, options):
        """Run a definition whose calls on constants become nodes."""

        def constant_call(name, values):
            constants = [build(Constant, {"value": v}, []) for v in values]
            node = build(Pointwise, {"name": name}, constants)
            return _Recorded(node, build, binary, ARITHMETIC)

        token = constant_calls.set(constant_call)
        try:
            result = function(*recorded, **options)
        finally:
            constant_calls.reset(token)
        return result.pair if isinstance(result, _Recorded) else result

    def subscript(n):
        """Literal integers, or arithmetic on the indices of written-out loops."""
        if isinstance(n, ast.Tuple):
            return tuple(map(subscript, n.elts))
        if any(isinstance(x, ast.Name) for x in ast.walk(n)):
            return _integer(n, integer)
        return ast.literal_eval(n)

    def literal_position(k):
        """An index of one axis: arithmetic on loop indices, or a literal."""
        if any(isinstance(x, ast.Name) for x in ast.walk(k)):
            found = subscript(k)
            if type(found) is not int or found < 0:
                raise ValueError("expected an in-bounds, nonnegative index")
            return found
        return _literal_index(k)

    def compound(n):
        """Whether evaluate handles this expression itself."""
        if isinstance(n, ast.Subscript):
            value = n.value
            return (
                isinstance(value, ast.Name)
                and isinstance(env.get(value.id), _Parts)
                or compound(value)
            )
        return isinstance(n, ast.Call) and (
            resolve(n.func) in (fori_loop, scan)
            or _local_call(n, env)
            or _vmap_call(n, resolve) is not None
        )

    def emit(n):
        if isinstance(n, ast.Name) and type(env.get(n.id)) is int:
            return build(Constant, {"value": env[n.id]}, [])
        if isinstance(n, ast.Name) and n.id in env:
            if not isinstance(env[n.id], tuple) or isinstance(env[n.id], _Parts):
                raise ValueError(f"{n.id} is not one value")
            return env[n.id]
        if not operators and compound(n):
            value = evaluate(n)
            if not isinstance(value, tuple) or isinstance(value, _Parts):
                raise ValueError(f"expected one value: {ast.unparse(n)}")
            return value
        if operators and isinstance(n, ast.Tuple):
            return build(Tuple, {}, [emit(x) for x in n.elts])
        if isinstance(n, ast.Attribute) and n.attr == "T":
            return build(Transpose, {}, [emit(n.value)])
        if _length_call(n, env, resolve) is not None and not operators:
            return build(Length, {}, [emit(n.args[0])])
        if not operators and _update_call(n) is not None:
            array, index, name, new = _update_call(n)
            index = tuple(literal_position(k) for k in index)
            values = emit(array), emit(new)
            if dry:
                return None, None
            x, v = (_Recorded(e, build, binary, ARITHMETIC) for e in values)
            return x._axiom_update(index, name, v).pair
        if isinstance(n, ast.Call) and isinstance(resolve(n.func), Shaping):
            return rearrange(n, resolve(n.func))
        if isinstance(n, ast.Call) and not operators:
            found = _options(resolve(n.func), n)
            if found is not None:
                values = [emit(a) for a in found[0]]
                if dry:
                    return None, None
                recorded = [_Recorded(v, build, binary, ARITHMETIC) for v in values]
                return with_constants(resolve(n.func), recorded, found[1])
        if isinstance(n, ast.Call) and not n.keywords:
            child = resolve(n.func)
            function = ops.of(child)
            if function is not None:
                # A boolean parameter, such as where's condition, takes a comparison.
                conditions.update(
                    id(x)
                    for x, p in zip(n.args, function.params, strict=False)
                    if p is BOOL
                )
            args = [emit(x) for x in n.args]
            if child is vector_sum:
                if operators or len(args) != 1:
                    raise TypeError("sum expects one array")
                return build(Unary, {"op": "sum"}, args)
            if child is vector_size:
                if operators or len(args) != 1:
                    raise TypeError("size expects one array")
                if dry:
                    return None, None
                return _Recorded(*args, build, binary, ARITHMETIC)._axiom_length().pair
            defined = ops.composite(child)
            if defined is not None:
                if operators:
                    raise TypeError(f"{defined.name} is not an operator")
                if dry:
                    return None, None
                recorded = [
                    _static_int(n.args[k])
                    if k in defined.static
                    else _Recorded(a, build, binary, ARITHMETIC)
                    for k, a in enumerate(args)
                ]
                return with_constants(defined, recorded, {})
            if function is not None:
                if operators or len(args) != len(function.params):
                    raise TypeError(
                        f"{function.name} expects {len(function.params)} arguments"
                    )
                return build(Pointwise, {"name": function.name}, args)
            if not inspect.isfunction(child):
                raise ValueError("expected a direct call to an Axiom function")
            return build(Apply, {"function": child}, args)
        if isinstance(n, ast.BinOp):
            if isinstance(n.op, ast.Pow):
                if (
                    operators
                    or not isinstance(n.right, ast.Constant)
                    or type(n.right.value) is not int
                ):
                    raise ValueError("power requires a literal integer")
                return build(Power, {"exponent": n.right.value}, [emit(n.left)])
            children = [emit(n.left), emit(n.right)]
            return binary(n.op, children, ARITHMETIC, "unsupported binary operator")
        if (
            isinstance(n, ast.Compare)
            and len(n.ops) == 1
            and (
                operators or (predicate and n is body[-1].value) or id(n) in conditions
            )
        ):
            children = [emit(n.left), emit(n.comparators[0])]
            return binary(n.ops[0], children, RELATIONS, "unsupported comparison")
        if isinstance(n, ast.Compare) and id(n) in conditions:
            # A chain such as 0 < x < 1 holds when each link does.
            terms = [emit(n.left), *map(emit, n.comparators)]
            links = [
                binary(op, [a, b], RELATIONS, "unsupported comparison")
                for op, a, b in zip(n.ops, terms, terms[1:], strict=False)
            ]
            result = links[0]
            for link in links[1:]:
                result = build(Binary, {"op": "and"}, [result, link])
            return result
        if (
            isinstance(n, ast.BoolOp)
            and isinstance(n.op, ast.And)
            and id(n) in conditions
        ):
            result = emit(n.values[0])
            for value in n.values[1:]:
                result = build(Binary, {"op": "and"}, [result, emit(value)])
            return result
        if not operators:
            if isinstance(n, ast.Constant) and type(n.value) in (int, float):
                return build(Constant, {"value": n.value}, [])
            if isinstance(n, ast.Subscript) and not _plain(n.slice):
                index = tuple(literal_position(k) for k in _axes_of(n.slice))
                value = emit(n.value)
                if dry:
                    return None, None
                recorded = _Recorded(value, build, binary, ARITHMETIC)
                return recorded._axiom_take(index).pair
            if isinstance(n, ast.Subscript):
                index = subscript(n.slice)
                indices = index if isinstance(index, tuple) else (index,)
                if not indices or any(type(i) is not int or i < 0 for i in indices):
                    raise ValueError("expected an in-bounds, nonnegative literal index")
                return build(Index, {"index": index}, [emit(n.value)])
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                return build(Unary, {"op": "neg"}, [emit(n.operand)])
        raise ValueError(f"unsupported expression: {ast.unparse(n)}")

    for stmt in body[:-1]:
        assign(stmt)
    expr = body[-1].value
    if predicate:
        # Scalar comparisons, possibly chained or joined by and.
        def allow(n):
            if isinstance(n, ast.Compare):
                conditions.add(id(n))
            elif isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And):
                conditions.add(id(n))
                for value in n.values:
                    allow(value)
            else:
                raise TypeError("expected scalar comparisons joined by and")

        allow(expr)
    result, value = emit(expr)
    if dry:
        return None
    for name, (node, _) in reversed(statements):
        result = Let(Var(name, node.sort), node, result)
    return value, Program(inputs, result)
