"""Test code that Axiom cannot read: against a formula, or for properties of a matrix.

The code is only called with NumPy arrays. A passing test covers the inputs it ran on.
"""

from collections.abc import Callable
from dataclasses import dataclass

from ..backends.jax_program import dimensions
from ..capture import Program
from ..core import ONE, Entry, Operator
from .numerics import NumericalReport, _rational, _reference


def _show(x, digits):
    try:
        return f"{float(x):.{digits}g}"
    except OverflowError:  # An exact value can be larger than any float.
        return "-inf" if x < 0 else "inf"


@dataclass(frozen=True)
class Comparison:
    """Largest errors over the cases. ``failure`` is the case that did not pass."""

    status: str
    checked: int
    exact: bool
    largest_error: object
    largest_relative_error: object
    rtol: float
    atol: float
    scale: str
    implementation: str
    reference: str
    failure: NumericalReport | None = None

    def __str__(self):
        kind = "exact values" if self.exact else "computed values"
        lines = [
            f"{self.status} after {self.checked} cases",
            f"  {self.implementation} against the {kind} of {self.reference}",
        ]
        lines.append(
            f"  Largest error {_show(self.largest_error, 3)},"
            f" relative {_show(self.largest_relative_error, 3)}"
        )
        if self.failure is not None:
            f = self.failure
            if f.expected is not None:
                lines.append(
                    f"  At {f.index}: expected {_show(f.expected, 17)},"
                    f" computed {_show(f.computed, 17)}"
                )
            if f.detail:
                lines.append(f"  {f.detail}")
        return "\n".join(lines)


@dataclass(frozen=True)
class Property:
    """The largest error of one property, relative to the size of its terms."""

    name: str
    status: str
    error: float
    probe: int


@dataclass(frozen=True)
class OperatorCheck:
    status: str
    properties: tuple[Property, ...]
    probes: int
    seed: int
    rtol: float
    input_shape: tuple
    output_shape: tuple
    dtype: str
    implementation: str

    def __str__(self):
        lines = [
            f"{self.status} on {self.probes} random inputs of shape {self.input_shape}"
        ]
        lines += [
            f"  {p.name:<12} {p.status}  largest error {p.error:.3g}"
            for p in self.properties
        ]
        return "\n".join(lines)


def _name(fn):
    if isinstance(fn, Program):
        return str(fn.expression)
    owner, name = getattr(fn, "__module__", None), getattr(fn, "__qualname__", None)
    return f"{owner}.{name}" if owner and name else type(fn).__name__


def _tolerances(*values):
    if not all(0 <= v < float("inf") for v in values):
        raise ValueError("tolerances must be finite and nonnegative")


def _formula(program):
    """The exact values of a captured operator program."""
    import numpy as np
    import sympy as sp

    symbols = program.inputs
    if not isinstance(program.expression, (Operator, Entry)) or not all(
        isinstance(x, Operator) for x in symbols
    ):
        raise TypeError("expected a captured program over operators")

    def value(args):
        arrays = []
        for symbol, arg in zip(symbols, args, strict=True):
            array = np.asarray(arg)
            if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
                raise ValueError("expected finite real inputs")
            if array.ndim == 1 and symbol.domain == ONE:
                array = array[:, None]  # Operators take vectors as columns.
            arrays.append(array)
        sizes = {s.name: n for s, n in dimensions(symbols, arrays)[0].items()}
        bindings = {
            symbol.name: sp.Matrix(
                *array.shape,
                [sp.Rational(*_rational(x).as_integer_ratio()) for x in array.flat],
            )
            for symbol, array in zip(symbols, arrays, strict=True)
        }
        try:
            result = program.evaluate(bindings, sizes)
        except ValueError as exc:
            if str(exc) in ("OUTSIDE_PRECONDITION", "UNDEFINED"):
                return None, f"The formula does not apply: {exc}"
            raise
        if isinstance(program.expression, Entry):
            return np.array(_rational(result), dtype=object), ""
        found = np.empty(result.shape, dtype=object)
        for index in np.ndindex(result.shape):
            found[index] = _rational(result[index])
        return found, ""

    return value


def _values(reference):
    """How to compute the expected values, and whether they are exact."""
    import numpy as np

    if isinstance(reference, Program):
        return _formula(reference), True
    if getattr(reference, "__axiom_spec__", False):
        exact = _reference(reference, reference, None)
        return lambda args: exact([np.asarray(x) for x in args]), True
    if not callable(reference):
        raise TypeError("expected a captured program, an @ax.spec function or code")

    def value(args):
        # A copy, since both functions may return the same buffer.
        found = np.array(reference(*args))
        if found.dtype.kind not in "iuf" or not np.isfinite(found).all():
            raise ValueError("the reference returned nonfinite or unsupported values")
        return found, ""

    return value, False


def _copies(args):
    import numpy as np

    return tuple(np.array(x) if isinstance(x, np.ndarray) else x for x in args)


def check_against(
    fn: Callable,
    reference,
    cases,
    *,
    rtol=1e-12,
    atol=0,
    scale="entry",
) -> Comparison:
    """Compare any function with a reference on concrete inputs.

    ``reference`` is a program from ``ax.capture``, an ``@ax.spec`` function, or
    other code. The first two are evaluated exactly, which suits small inputs. Each
    case holds the arguments for both. An entry passes if its error is at most
    ``atol + rtol * size``, where size is the expected entry, or with
    ``scale="array"`` the largest expected entry of the result.
    """
    import numpy as np

    _tolerances(rtol, atol)
    if not callable(fn):
        raise TypeError("expected a function to test")
    if scale not in ("entry", "array"):
        raise ValueError("scale is 'entry' or 'array'")
    expected_values, exact = _values(reference)
    rel, absolute = _rational(rtol), _rational(atol)
    number = _rational if exact else np.longdouble
    worst, worst_relative = 0, 0
    status, failure, count = "PASSED", None, 0

    def failed(args, detail, status="FAILED", **found):
        return status, NumericalReport(
            status,
            args,
            detail=detail,
            rtol=rel,
            atol=absolute,
            implementation=_name(fn),
            **found,
        )

    for count, case in enumerate(cases, 1):
        args = tuple(case) if isinstance(case, (tuple, list)) else (case,)
        expected, detail = expected_values(_copies(args))
        if expected is None:
            status, failure = failed(args, detail, "OUT_OF_DOMAIN")
            break
        try:
            with np.errstate(all="ignore"):
                computed = np.asarray(fn(*_copies(args)))
        except ArithmeticError as exc:
            status, failure = failed(args, f"{type(exc).__name__}: {exc}")
            break
        if computed.ndim == 1 and expected.shape == (*computed.shape, 1):
            expected = expected[:, 0]
        elif expected.ndim == 1 and computed.shape == (*expected.shape, 1):
            computed = computed[:, 0]
        if computed.shape != expected.shape:
            detail = f"Shape {computed.shape} differs from {expected.shape}"
            status, failure = failed(args, detail)
            break
        if computed.dtype.kind not in "iuf" or not np.isfinite(computed).all():
            status, failure = failed(args, "Nonfinite or unsupported result")
            break
        if not computed.size:
            continue
        if exact:
            values = np.empty(computed.shape, dtype=object)
            for index in np.ndindex(computed.shape):
                values[index] = _rational(computed[index])
        else:
            expected, values = (x.astype(np.longdouble) for x in (expected, computed))
        # A difference of scalars is no array.
        error, size = (np.asarray(abs(x)) for x in (values - expected, expected))
        if scale == "array":
            size = np.full_like(size, size.max())
        excess = np.asarray(error - number(rel) * size)
        index = np.unravel_index(int(np.argmax(excess)), excess.shape)
        index = tuple(map(int, index))
        worst = max(worst, error.max())
        small = (size == 0).astype(bool)
        if error[small].any():
            worst_relative = float("inf")
        elif not small.all():
            ratios = error[~small] / size[~small]
            worst_relative = max(worst_relative, ratios.max())
        if excess[index] > number(absolute):
            status, failure = failed(
                args,
                "",
                expected=expected[index],
                computed=computed[index],
                absolute_error=error[index],
                relative_error=error[index] / size[index] if size[index] else None,
                index=index,
            )
            break
    if not count:
        raise ValueError("expected at least one case")
    return Comparison(
        status,
        count,
        exact,
        worst,
        worst_relative,
        rtol,
        atol,
        scale,
        _name(fn),
        _name(reference),
        failure,
    )


def check_operator(
    apply: Callable,
    example,
    *,
    adjoint: Callable | None = None,
    symmetric=False,
    semidefinite=False,
    probes=10,
    seed=0,
    rtol=1e-9,
) -> OperatorCheck:
    """Test on random inputs that code applies a matrix it never forms.

    ``example`` is an array with the shape and dtype of an input. The test is always
    for linearity: ``A(x + c y) = A(x) + c A(y)`` and ``A(0) = 0``. It can also be for
    ``<A(x), y> = <x, B(y)>`` with ``adjoint=B``, for ``<A(x), y> = <x, A(y)>`` with
    ``symmetric=True`` and for ``<x, A(x)> >= 0`` with ``semidefinite=True``.
    Errors are relative to the usual size of the terms that are compared.
    """
    import numpy as np

    _tolerances(rtol)
    if type(probes) is not int or probes < 1:
        raise ValueError("probes must be a positive integer")
    example = np.asarray(example)
    if example.dtype.kind != "f" or not example.size:
        raise TypeError("example must be a nonempty array of real floats")
    rng = np.random.default_rng(seed)

    def draw(shape):
        return rng.standard_normal(shape).astype(example.dtype)

    def call(fn, x, shape=None):
        found = np.asarray(fn(x.copy()))
        if found.dtype.kind not in "iuf":
            raise TypeError("expected a real array as the result")
        if shape is not None and found.shape != shape:
            raise ValueError(f"result has shape {found.shape}, expected {shape}")
        return found.astype(np.float64)

    def inner(x, y):
        return float(np.vdot(x.astype(np.float64), y))

    def norm(x):
        x = x.astype(np.float64).ravel()
        largest = float(np.max(np.abs(x), initial=0))
        if not largest or not np.isfinite(largest):
            return largest
        # The squares of very large or small entries are out of range.
        return largest * float(np.linalg.norm(x / largest))

    def ratio(error, size):
        if not np.isfinite(error) or not np.isfinite(size):
            return float("inf")
        return error / size if size else float("inf") if error else 0.0

    def mismatch(a, b, *sizes):
        # Products of unrelated random vectors get smaller, compared to the norms, as
        # the arrays grow. Without the root a mistake would look small in large ones.
        return ratio(abs(a - b) * np.sqrt(max(example.size, origin.size)), sum(sizes))

    errors = {"linear": [], "adjoint": [], "symmetric": [], "semidefinite": []}
    origin = call(apply, np.zeros_like(example))
    output = origin.shape
    if (symmetric or semidefinite) and output != example.shape:
        raise ValueError("a symmetric or semidefinite operator keeps the shape")
    with np.errstate(all="ignore"):
        for k in range(probes):
            x, y = draw(example.shape), draw(example.shape)
            # Other sizes show clipping, thresholds and constants.
            c = example.dtype.type((-1.5, 1000.0, 0.001)[k % 3])
            ax, ay = call(apply, x, output), call(apply, y, output)
            total = call(apply, x + c * y, output)
            size = norm(ax) + abs(float(c)) * norm(ay)
            difference = norm(total - ax - float(c) * ay) + norm(origin)
            errors["linear"].append(ratio(difference, size))
            if adjoint is not None:
                z = draw(output)
                back = call(adjoint, z, example.shape)
                sizes = norm(z) * norm(ax), norm(x) * norm(back)
                gap = mismatch(inner(z, ax), inner(x, back), *sizes)
                errors["adjoint"].append(gap)
            if symmetric:
                sizes = norm(y) * norm(ax), norm(x) * norm(ay)
                gap = mismatch(inner(y, ax), inner(x, ay), *sizes)
                errors["symmetric"].append(gap)
            if semidefinite:
                below = max(0.0, -inner(x, ax))
                errors["semidefinite"].append(ratio(below, norm(x) * norm(ax)))
    found = []
    for name, values in errors.items():
        if values:
            k = max(range(len(values)), key=values.__getitem__)
            status = "PASSED" if values[k] <= rtol else "FAILED"
            found.append(Property(name, status, values[k], k))
    passed = all(p.status == "PASSED" for p in found)
    return OperatorCheck(
        "PASSED" if passed else "FAILED",
        tuple(found),
        probes,
        seed,
        rtol,
        example.shape,
        output,
        str(example.dtype),
        _name(apply),
    )
