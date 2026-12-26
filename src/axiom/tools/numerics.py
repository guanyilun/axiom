"""Compare concrete executions with the exact meaning of an Axiom reference."""

import ast
import operator
from dataclasses import dataclass, replace
from fractions import Fraction

from ..equivalence import _compile, _guard_args, _lower, _shapes
from ..lean import Report
from ..ops import OutsideDomain
from ..verification import verify

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.MatMult: operator.matmul,
    ast.Pow: operator.pow,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def _rational(x):
    if getattr(x, "is_Rational", None) is False:
        # An irrational exact value, approximated far below any tolerance.
        return Fraction(str(x.evalf(60)))
    if hasattr(x, "as_numer_denom"):
        a, b = x.as_numer_denom()
        return Fraction(int(a), int(b))
    if isinstance(x, Fraction):
        return x
    if hasattr(x, "as_integer_ratio"):
        return Fraction(*x.as_integer_ratio())
    return Fraction(operator.index(x))


def _arithmetic(op, a, b):
    result = _OPS[type(op)](a, b)
    # Empty dot products can return a native integer.
    return Fraction(result) if type(result) is int else result


def _exact(fn, args, predicate=False):
    # _compile validates the fragment and direct calls before this interpretation.
    return _lower(fn, args, _exact, [], {}, predicate, arithmetic=_arithmetic)


@dataclass(frozen=True)
class NumericalReport:
    status: str
    inputs: tuple
    expected: Fraction | None = None
    computed: object = None
    absolute_error: Fraction | None = None
    relative_error: Fraction | None = None
    index: tuple = ()
    detail: str = ""
    rtol: Fraction | None = None
    atol: Fraction | None = None
    implementation: str | None = None


@dataclass(frozen=True)
class Execution:
    backend: str
    version: str
    devices: tuple
    dtype: str
    shapes: tuple
    x64_enabled: bool


@dataclass(frozen=True)
class Audit:
    formal: Report
    numerical: NumericalReport
    checked: int
    executions: tuple[Execution, ...] = ()
    rewrite: Report | None = None

    def __str__(self):
        r = self.numerical
        lines = [
            f"Exact arithmetic  {self.formal.status}",
            f"Numerical check   {r.status} after {self.checked} cases",
        ]
        if self.rewrite is not None:
            lines.insert(1, f"Rewrite proof     {self.rewrite.status}")
        for e in self.executions:
            lines.append(f"{e.backend} {e.version}  {e.devices}  {e.dtype}  {e.shapes}")
        if r.status != "PASSED":
            lines.extend(
                [
                    f"  Inputs    {r.inputs}",
                    *([f"  Index     {r.index}"] if r.index else []),
                    f"  Expected  {r.expected}",
                    f"  Computed  {r.computed}",
                ]
            )
            if r.absolute_error is not None:
                lines.append(f"  Absolute error  {r.absolute_error}")
                if r.relative_error is not None:
                    lines.append(f"  Relative error  {r.relative_error}")
        if r.detail:
            lines.append(r.detail)
        return "\n".join(lines)


def _compare(args, expected, computed, rel, abs_tol):
    import numpy as np

    if expected.shape != computed.shape:
        return NumericalReport(
            "FAILED", args, detail="Output shape differs from specification"
        )
    for idx in np.ndindex(expected.shape):
        target = _rational(expected[idx])
        value = computed[idx]
        if computed.dtype.kind not in "iuf" or not np.isfinite(value):
            return NumericalReport(
                "FAILED",
                args,
                target,
                value,
                index=idx,
                detail="Nonfinite or unsupported result",
            )
        error = abs(_rational(value) - target)
        if error > abs_tol + rel * abs(target):
            return NumericalReport(
                "FAILED",
                args,
                target,
                value,
                error,
                error / abs(target) if target else None,
                idx,
            )
    return NumericalReport("PASSED", args)


def _reference(fn, ref, guard):
    """The exact values of a specification, or why it does not apply to the inputs."""
    import numpy as np

    _compile(fn, ref, (), {}, set())
    _, shapes = _shapes(ref)

    def value(args):
        exact = []
        length = None
        for arg, shape in zip(args, shapes, strict=True):
            arr = np.asarray(arg)
            if arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
                raise ValueError("expected finite real inputs")
            dims = shape.dims
            if dims == ("n",) and arr.ndim == 1:
                if length is None:
                    length = len(arr)
                dims = (length,)
            if arr.shape != dims or (
                shape.symmetric and not np.array_equal(arr, arr.T)
            ):
                raise ValueError("input violates shape or symmetry contract")
            if arr.ndim and type(arg) is not np.ndarray:
                raise TypeError("use NumPy arrays for vectors and matrices")
            exact.append(
                np.vectorize(_rational, otypes=[object])(arr)
                if arr.ndim
                else _rational(arr.item())
            )
        try:
            if guard and not _exact(guard, _guard_args(guard, exact), True):
                return None, "Precondition is false"
            return np.asarray(_exact(ref, exact), dtype=object), ""
        except ZeroDivisionError:
            return None, "Reference divides by zero"
        except OutsideDomain as exc:
            return None, str(exc)

    return value


def _prepare(fn, rtol, atol):
    import numpy as np

    if not hasattr(fn, "__axiom_impl__"):
        raise TypeError("expected an @ax.implements function")
    value = _reference(fn, fn.__axiom_impl__, fn.__axiom_requires__)
    rel, abs_tol = map(_rational, (rtol, atol))
    if min(rel, abs_tol) < 0:
        raise ValueError("tolerances must be nonnegative")

    def check(args):
        expected, detail = value(args)
        if expected is None:
            return NumericalReport("OUT_OF_DOMAIN", args, detail=detail)
        try:
            with np.errstate(all="ignore"):
                computed = np.asarray(fn(*args))
        except ArithmeticError as exc:
            return NumericalReport("FAILED", args, detail=str(exc))
        return _compare(args, expected, computed, rel, abs_tol)

    def measured(args):
        snapshot = tuple(x.copy() if isinstance(x, np.ndarray) else x for x in args)
        return replace(
            check(args),
            inputs=snapshot,
            rtol=rel,
            atol=abs_tol,
            implementation=f"{fn.__module__}.{fn.__qualname__}",
        )

    return measured


def check_numerics(fn, *args, rtol=1e-12, atol=0):
    """Execute one concrete case. NumPy is only needed for numerical checks."""
    return _prepare(fn, rtol, atol)(args)


def audit(fn, cases, *, rtol=1e-12, atol=0, backend=None, jit=None, dtype=None):
    """Verify once and compare concrete executions with the exact reference."""
    from .compilation import Kernel
    from .compilation import jit as compile_jax

    if backend not in (None, "numpy", "jax"):
        raise ValueError("expected backend='numpy' or 'jax'")
    if isinstance(fn, Kernel) or backend == "jax" or jit:
        if backend == "numpy" or jit is False:
            raise ValueError("JAX audits require a compiled kernel")
        if isinstance(fn, Kernel):
            if dtype is not None:
                raise ValueError("set dtype when constructing the kernel")
            kernel = fn
        else:
            kernel = compile_jax(fn, dtype=dtype)
        from .compiled_audit import compiled_audit

        return compiled_audit(kernel, cases, rtol, atol)
    if dtype is not None:
        raise ValueError("dtype requires the JAX backend")
    check = _prepare(fn, rtol, atol)
    formal = verify(fn)
    count = 0
    for count, args in enumerate(cases, 1):
        report = check(tuple(args))
        if report.status != "PASSED":
            break
    if not count:
        raise ValueError("expected at least one numerical case")
    return Audit(formal, report, count)
