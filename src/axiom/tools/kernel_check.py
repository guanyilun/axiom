"""Check one compiled kernel against its reference. Experimental.

JAX traces the kernel once at fixed sizes. That trace is read back as a program,
Lean proves the program equal to the reference over exact real numbers, and the
same trace is compiled. Rounding, XLA and the device are not covered.
"""

import re
from dataclasses import dataclass, field

from ..backends.kernels import STEP, THEOREM, kernel_source
from ..core import shape_of, size_names, size_value
from ..equivalence import source_claim
from ..frontends.loops import loop_hints
from ..lean import Report, run_lean
from ..program import Program
from .compilation import jit
from .jaxpr_reader import Unsupported, read


@dataclass(frozen=True)
class KernelCheck:
    """One executable and what was proved about it.

    PROVED: at these sizes, with exact real arithmetic and for inputs that satisfy
    the guard, every operation of the compiled program is defined and its result is
    the reference's. The guard is not checked when the kernel runs.
    UNKNOWN: Lean did not prove this. UNSUPPORTED: the kernel or the claim has a
    part the check has no rule for.
    """

    status: str
    reason: str
    sizes: tuple[tuple[str, int], ...]
    dtype: str
    shapes: tuple[tuple[int, ...], ...]
    # The jaxpr as JAX prints it, and the program it was read as.
    jaxpr: str
    program: Program | None
    report: Report | None
    _executable: object = field(repr=False)

    def __call__(self, *args):
        """Run the checked executable. Arguments are bound by position."""
        if len(args) != len(self.shapes):
            raise TypeError(f"expected {len(self.shapes)} arguments")
        for k, (arg, shape) in enumerate(zip(args, self.shapes, strict=True)):
            found = getattr(arg, "shape", None), str(getattr(arg, "dtype", None))
            if found != (shape, self.dtype):
                raise TypeError(
                    f"argument {k} is not an array of {self.dtype}{list(shape)}"
                )
        return self._executable(*args)


def _unproved(report: Report) -> str:
    """What the first error of the joined file is about."""
    error = re.search(r"\.lean:(\d+):\d+: error", report.diagnostics)
    before = report.source.splitlines()[: int(error[1])] if error else ()
    if any(line.startswith(f"theorem {STEP} ") for line in before):
        return "that the kernel equals the implementation"
    return "the claim about the implementation"


def check_kernel(
    fn,
    *inputs,
    sizes: dict[str, int] | None = None,
    dtype: str = "float32",
    invariant=None,
    decreases=None,
) -> KernelCheck:
    """Trace the kernel of an ``@ax.implements`` function, check it and compile it.

    ``sizes`` gives each named size, such as ``{"n": 2000}``.
    """
    import jax

    sizes = dict(sizes or {})
    if dtype not in ("float32", "float64"):
        raise ValueError("expected float32 or float64")
    if any(type(k) is not int or k <= 0 for k in sizes.values()):
        raise ValueError("sizes are positive integers")
    claim = source_claim(fn, fn.__axiom_impl__, inputs)
    variables = claim.implementation.inputs
    names = size_names(v.sort for v in variables)
    if set(names) != set(sizes):
        raise ValueError(f"supply one size for each of {list(names)}")
    sizes = {name: sizes[name] for name in names}
    shapes = tuple(
        tuple(size_value(d, sizes) for d in shape_of(v.sort)) for v in variables
    )
    kernel = jit(fn, *inputs, dtype=dtype)
    traced = jax.jit(kernel).trace(
        *(jax.ShapeDtypeStruct(shape, dtype) for shape in shapes)
    )
    status, reason, program, report = "UNSUPPORTED", "", None, None
    try:
        for size in {d for v in variables for d in shape_of(v.sort)} - set(names):
            raise Unsupported(f"an array of size {size}")
        # The jaxpr does not show a tuple or dictionary around the result.
        if traced.out_tree != jax.tree.structure(0):
            raise Unsupported("a result that is not one array")
        program = read(traced.jaxpr, variables, sizes, dtype)
        wanted = claim.implementation.body.sort
        if shape_of(program.body.sort) != shape_of(wanted):
            raise Unsupported(f"a result of sort {program.body.sort}, not {wanted}")
        source = kernel_source(
            claim.implementation,
            claim.reference,
            claim.guard,
            program,
            sizes,
            loop_hints(invariant, decreases),
        )
    except (Unsupported, TypeError, ValueError) as error:
        reason = str(error)
    else:
        report = run_lean(source, THEOREM)
        status = report.status
        if status != "PROVED":
            reason = f"Lean did not prove {_unproved(report)}"
    return KernelCheck(
        status,
        reason,
        tuple(sizes.items()),
        dtype,
        shapes,
        str(traced.jaxpr),
        program,
        report,
        traced.lower().compile(),
    )
