"""Random well-typed programs, and their values by NumPy on exact numbers.

A program is Python source, so that plain Python can run it without any of
Axiom. NumPy on exact numbers is the independent meaning every layer is
compared with.
"""

import operator
import random
from dataclasses import dataclass, field
from fractions import Fraction
from types import SimpleNamespace

from axiom.core import REAL, Matrix, Var, Vector

INPUTS = (
    Var("x", Vector("n")),
    Var("y", Vector("n")),
    Var("u", Vector("m")),
    Var("A", Matrix("m", "n")),
    Var("c", REAL),
    Var("d", REAL),
)
VALUES = tuple(map(Fraction, (-2, -1, "-1/2", 0, 0, "1/2", 1, 1, 2, 3)))


class Undefined(ValueError):
    """The program has no value at this input."""


@dataclass
class Watch:
    """Whether rounding could change which way a program goes."""

    fragile: bool = False


class Exact:
    """A rational that notes when a float64 computation could differ in kind."""

    __slots__ = ("inexact", "value", "watch")

    def __init__(self, value, watch, inexact=False):
        self.value = Fraction(value)
        self.watch = watch
        self.inexact = inexact or Fraction(float(self.value)) != self.value

    def _with(self, other, op, swap=False):
        if not isinstance(other, Exact):
            if not isinstance(other, int | float | Fraction):
                return NotImplemented
            other = Exact(Fraction(other), self.watch)
        a, b = (other, self) if swap else (self, other)
        inexact = a.inexact or b.inexact
        if op is operator.truediv and b.value == 0:
            self.watch.fragile |= b.inexact
            raise Undefined("division by zero")
        return Exact(op(a.value, b.value), self.watch, inexact)

    def _compare(self, other, op):
        if not isinstance(other, Exact):
            if not isinstance(other, int | float | Fraction):
                return NotImplemented
            other = Exact(Fraction(other), self.watch)
        near = abs(self.value - other.value) < Fraction(1, 10**6)
        self.watch.fragile |= near and (self.inexact or other.inexact)
        return op(self.value, other.value)

    def __pow__(self, k):
        return Exact(self.value**k, self.watch, self.inexact)

    def __neg__(self):
        return Exact(-self.value, self.watch, self.inexact)

    def __abs__(self):
        return Exact(abs(self.value), self.watch, self.inexact)

    __hash__ = None


for _name in ("add", "sub", "mul", "truediv"):
    _op = getattr(operator, _name)
    setattr(Exact, f"__{_name}__", lambda a, b, op=_op: a._with(b, op))
    setattr(Exact, f"__r{_name}__", lambda a, b, op=_op: a._with(b, op, True))
for _name in ("lt", "le", "gt", "ge", "eq", "ne"):
    _op = getattr(operator, _name)
    setattr(Exact, f"__{_name}__", lambda a, b, op=_op: a._compare(b, op))


def run(source, point):
    """What plain Python returns at the point, and whether rounding could
    change a decision. Raises Undefined."""
    import numpy as np

    watch = Watch()

    def number(value):
        return Exact(value, watch)

    class Array(np.ndarray):
        """An array with JAX's functional updates."""

        def __truediv__(self, other):
            # A scalar divisor must not be zero, even if it divides no entry.
            if isinstance(other, int | float):
                other = number(other)
            if isinstance(other, Exact) and other.value == 0:
                watch.fragile |= other.inexact
                raise Undefined("division by zero")
            return super().__truediv__(other)

        @property
        def at(self):
            def update(k, combine):
                new = self.copy()
                new[k] = combine(new[k])
                return new

            return Indexed(
                lambda k: SimpleNamespace(
                    set=lambda v: update(k, lambda old: v),
                    add=lambda v: update(k, lambda old: old + v),
                )
            )

    class Indexed:
        def __init__(self, get):
            self.get = get

        def __getitem__(self, k):
            return self.get(k)

    def array(value, shape):
        found = np.empty(shape, dtype=object)
        for index in np.ndindex(*shape):
            entry = value
            for k in index:
                entry = entry[k]
            found[index] = entry if isinstance(entry, Exact) else number(entry)
        return found.view(Array)

    def result(value):
        # A subclass of ndarray keeps a single entry in an array.
        if isinstance(value, np.ndarray):
            value = value.view(Array) if value.ndim else value.item()
        return value if isinstance(value, np.ndarray | Exact) else number(value)

    def extreme(name):
        def reduce(a, axis=None):
            if (a.size if axis is None else a.shape[axis]) == 0:
                raise Undefined("no entries")
            return result(getattr(np, name)(a, axis=axis))

        return reduce

    def total(name):
        def reduce(a, axis=None):
            return result(getattr(np, name)(a, axis=axis))

        return reduce

    def mean(a, axis=None):
        count = a.size if axis is None else a.shape[axis]
        if count == 0:
            raise Undefined("no entries")
        return total("sum")(a, axis) / count

    def where(test, a, b):
        return result(np.where(test, a, b))

    def matmul(a, b):
        return result(np.dot(a, b))

    def cond(test, yes, no):
        return result(yes() if test else no())

    def fori_loop(start, stop, body, state):
        state = result(state)
        for k in range(start, stop):
            state = body(k, state)
        return state

    def vmap(f):
        def rows(a):
            found = [f(row) for row in a]
            inner = np.shape(found[0]) if found else ()
            return array(found, (len(found), *inner))

        return rows

    anp = SimpleNamespace(
        abs=np.abs,
        sum=total("sum"),
        prod=total("prod"),
        max=extreme("max"),
        min=extreme("min"),
        mean=mean,
        cumsum=np.cumsum,
        cumprod=np.cumprod,
        dot=matmul,
        maximum=np.maximum,
        minimum=np.minimum,
        where=where,
        all=lambda a: bool(np.all(a)),
        any=lambda a: bool(np.any(a)),
    )
    lax = SimpleNamespace(cond=cond, fori_loop=fori_loop)
    scope = {"anp": anp, "lax": lax, "ax": SimpleNamespace(vmap=vmap)}
    exec(source, scope)  # noqa: S102  Our own text.
    args = []
    sizes = {"n": len(point[0]), "m": len(point[2])}
    for var, value in zip(INPUTS, point, strict=True):
        if var.sort is REAL:
            args.append(number(value))
        elif isinstance(var.sort, Vector):
            args.append(array(value, (len(value),)))
        else:
            args.append(array(value, (sizes["m"], sizes["n"])))
    try:
        found = scope["f"](*args)
    except (IndexError, ZeroDivisionError) as error:
        raise Undefined(str(error)) from None

    def plain(value):
        if isinstance(value, np.ndarray):
            return tuple(map(plain, value))
        if isinstance(value, Exact):
            return value.value
        return value if isinstance(value, bool | np.bool_) else Fraction(value)

    return plain(found), watch.fragile


@dataclass
class Generator:
    """Source text of random programs. The same seed gives the same programs."""

    random: random.Random
    scalars: list = field(default_factory=list)
    vectors: list = field(default_factory=list)  # Pairs of text and size.
    inside: bool = False

    def pick(self, *choices):
        return self.random.choice(choices)

    def scalar(self, depth):
        leaf = ["c", "d", *self.scalars, self.pick("0", "1", "2", "-1", "0.5", "3")]
        if depth <= 0:
            return self.pick(*leaf)
        a = depth - 1
        kind = self.random.randrange(20)
        if kind < 5:
            return f"({self.scalar(a)} {self.pick('+', '-', '*')} {self.scalar(a)})"
        if kind == 5:
            # Axiom reads 1 / 3 in source as a third, and Python as a float.
            return f"({self.scalar(a)} / ({self.pick('c', 'd')} + {self.scalar(a)}))"
        if kind == 6:
            return f"(-{self.scalar(a)})"
        if kind == 7:
            return f"({self.scalar(a)}) ** {self.pick(2, 3)}"
        if kind == 8:
            name = self.pick("maximum", "minimum")
            return f"anp.{name}({self.scalar(a)}, {self.scalar(a)})"
        if kind == 9:
            return f"anp.abs({self.scalar(a)})"
        if kind == 10:
            return f"anp.where({self.truth(a)}, {self.scalar(a)}, {self.scalar(a)})"
        size = self.pick("n", "m")
        if kind == 11:
            return f"anp.dot({self.vector(size, a)}, {self.vector(size, a)})"
        if kind == 12:
            return f"({self.vector(size, a)})[{self.pick(0, 1, -1, -2)}]"
        if kind == 13 and not self.inside:
            return (
                f"lax.cond({self.truth(a)}, lambda: {self.scalar(a)}, "
                f"lambda: {self.scalar(a)})"
            )
        if kind in (14, 15) and not self.inside:
            return self.loop(a)
        if kind == 16:
            return f"anp.{self.pick('sum', 'max', 'mean')}({self.matrix(a)})"
        name = self.pick("sum", "sum", "prod", "max", "min", "mean")
        return f"anp.{name}({self.vector(size, a)})"

    def loop(self, depth):
        name = self.pick("x", "y", "u")
        inner = Generator(self.random, [f"{name}[i]", "s", "s"], [], True)
        init = self.scalar(0)
        # A sum of the state and something else, so that the state matters.
        step = f"s {self.pick('+', '-', '*')} {inner.scalar(min(depth, 1))}"
        return f"lax.fori_loop(0, {name}.shape[0], lambda i, s: {step}, {init})"

    def vector(self, size, depth):
        leaf = {"n": ["x", "y"], "m": ["u"]}[size]
        leaf += [text for text, known in self.vectors if known == size]
        if depth <= 0:
            return self.pick(*leaf)
        a = depth - 1
        kind = self.random.randrange(18)
        op = self.pick("+", "-", "*")
        if kind < 3:
            return f"({self.vector(size, a)} {op} {self.vector(size, a)})"
        if kind == 3:
            return f"({self.vector(size, a)} {op} {self.scalar(a)})"
        if kind == 4:
            return f"({self.scalar(a)} {op} {self.vector(size, a)})"
        if kind == 5:
            right = self.pick(self.vector(size, a), self.scalar(a))
            return f"({self.vector(size, a)} / {right})"
        if kind == 6:
            test = self.mask(size, a)
            return f"anp.where({test}, {self.vector(size, a)}, {self.vector(size, a)})"
        if kind == 7:
            return f"anp.{self.pick('cumsum', 'cumprod')}({self.vector(size, a)})"
        if kind == 8:
            other = "m" if size == "n" else "n"
            left = "A" if size == "m" else "A.T"
            return f"({left} @ {self.vector(other, a)})"
        if kind == 9 or kind > 14:
            name, axis = (
                self.pick("sum", "max", "min", "mean", "prod"),
                "nm".index(size),
            )
            return f"anp.{name}({self.matrix(a)}, axis={axis})"
        if kind == 10 and size == "n":
            return f"({self.matrix(a)})[{self.pick(0, 1, -1)}]"
        if kind == 11:
            how = self.pick("set", "add")
            k = self.pick(0, 1, -1)
            return f"({self.vector(size, a)}).at[{k}].{how}({self.scalar(a)})"
        if kind == 12 and size == "m" and not self.inside:
            row = Generator(self.random, [], [("r", "n")], True)
            return f"ax.vmap(lambda r: {row.scalar(a)})({self.matrix(0)})"
        if kind == 13:
            return f"(-{self.vector(size, a)})"
        return f"anp.abs({self.vector(size, a)})"

    def matrix(self, depth):
        if depth <= 0:
            return "A"
        a, op = depth - 1, self.pick("+", "-", "*")
        kind = self.random.randrange(5)
        if kind == 0:
            return f"({self.matrix(a)} {op} {self.matrix(a)})"
        if kind == 1:
            return f"({self.matrix(a)} {op} {self.scalar(a)})"
        if kind == 2:
            return f"({self.matrix(a)} {op} {self.vector('n', a)})"
        if kind == 3:
            return f"anp.cumsum({self.matrix(a)}, axis={self.pick(0, 1)})"
        return "A"

    def truth(self, depth):
        relation = self.pick("<", "<=", ">", ">=", "==", "!=")
        if depth > 0 and self.random.random() < 0.3:
            name = self.pick("all", "any")
            return f"anp.{name}({self.mask(self.pick('n', 'm'), depth - 1)})"
        return f"({self.scalar(depth - 1)} {relation} {self.scalar(depth - 1)})"

    def mask(self, size, depth):
        if depth > 0 and self.random.random() < 0.3:
            op = self.pick("&", "|")
            return f"({self.mask(size, depth - 1)} {op} {self.mask(size, depth - 1)})"
        relation = self.pick("<", "<=", ">", ">=", "==", "!=")
        right = self.pick(self.vector(size, depth - 1), self.scalar(depth - 1))
        return f"({self.vector(size, depth - 1)} {relation} {right})"

    def program(self, depth=2):
        lines = []
        for k in range(self.random.randrange(3)):
            # Later lines may use this value. If none does, it must still exist.
            if self.random.random() < 0.6:
                lines.append(f"t{k} = {self.scalar(depth - 1)}")
                self.scalars += [f"t{k}"] * 2
            else:
                size = self.pick("n", "m")
                lines.append(f"t{k} = {self.vector(size, depth - 1)}")
                self.vectors += [(f"t{k}", size)] * 2
        size = self.pick("scalar", "scalar", "n", "m")
        last = self.scalar(depth) if size == "scalar" else self.vector(size, depth)
        lines.append(f"return {last}")
        names = ", ".join(v.name for v in INPUTS)
        return f"def f({names}):\n" + "".join(f"    {line}\n" for line in lines)

    def point(self, n, m):
        def values(k):
            return tuple(self.random.choice(VALUES) for _ in range(k))

        rows = tuple(values(n) for _ in range(m))
        return (values(n), values(n), values(m), rows, *values(2))


def programs(seed, count, depth=2):
    """Program number k does not depend on how many are asked for."""
    for k in range(count):
        yield Generator(random.Random(f"{seed}-{k}")).program(depth)


def points(source, count=4):
    """Inputs of different small sizes, the empty ones included."""
    make = Generator(random.Random(source))
    sizes = [(2, 2), (3, 1), (1, 2), (0, 1), (2, 0), (0, 0)]
    for k in range(count):
        yield make.point(*(sizes[k] if k < len(sizes) else (2, 2)))
