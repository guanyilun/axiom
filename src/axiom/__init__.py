"""Mathematical contracts, formal verification and exact numerical checks."""

from importlib.metadata import version as _version

from .array_ops import sum
from .compilation import Kernel, jit
from .contracts import (
    Contract,
    Int,
    Predicate,
    contract,
    equal,
    injective,
    invertible,
    positive_definite,
    positive_entries,
)
from .equivalence import Matrix, Real, SymmetricMatrix, Vector, implements, spec
from .exact import certify_injectivity, check_certificate, evaluate
from .ir import (
    Expr,
    LinearOperator,
    Space,
    columns,
    diagonal,
    identity,
    inv,
    scalar,
    solve,
    trace,
    vector,
    zero,
)
from .lean import Report, verify
from .modular import Component, PipelineReport, Session, verified
from .numerics import Audit, NumericalReport, audit, check_numerics

__version__ = _version("axiom-prototype")

__all__ = [
    "Audit",
    "Component",
    "Contract",
    "Expr",
    "Int",
    "Kernel",
    "LinearOperator",
    "Matrix",
    "NumericalReport",
    "PipelineReport",
    "Predicate",
    "Real",
    "Report",
    "Session",
    "Space",
    "SymmetricMatrix",
    "Vector",
    "__version__",
    "audit",
    "certify_injectivity",
    "check_certificate",
    "check_numerics",
    "columns",
    "contract",
    "diagonal",
    "equal",
    "evaluate",
    "identity",
    "implements",
    "injective",
    "inv",
    "invertible",
    "jit",
    "positive_definite",
    "positive_entries",
    "scalar",
    "solve",
    "spec",
    "sum",
    "trace",
    "vector",
    "verified",
    "verify",
    "zero",
]
