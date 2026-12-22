"""Mathematical contracts, formal verification and exact numerical checks."""

from importlib.metadata import version as _version

from .array_ops import sum
from .capture import Program, capture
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
from .core import Expr as Term
from .core import (
    LinearOperator,
    Space,
    columns,
    diagonal,
    fold,
    identity,
    inv,
    scalar,
    solve,
    sort_of,
    substitute,
    trace,
    vector,
    walk,
    zero,
)
from .core import Operator as Expr
from .core import sort_named as Sort
from .discovery import Finding, conjectures, discover, refine, sufficient_conditions
from .equivalence import Matrix, Real, SymmetricMatrix, Vector, implements, spec
from .evidence import evidence, write_evidence
from .exact import certify_injectivity, check_certificate, evaluate
from .helpers import helper
from .lean import Obligation, Report, verify
from .libraries import LeanEnvironment, LeanLibrary, LeanTheorem
from .modular import Component, PipelineReport, Session, primitive, verified
from .numerics import Audit, NumericalReport, audit, check_numerics
from .operator_calls import ExternalLaw
from .optimization import Optimization, Trial, optimize
from .probability import Random, assume, expect
from .probability import theorem as moment
from .proposals import Proof
from .rewrites import register_rewrite, theorem
from .theorem import Theorem
from .transformations import plan
from .witness import find_counterexample

__version__ = _version("axiom-prototype")

__all__ = [
    "Audit",
    "Component",
    "Contract",
    "Expr",
    "ExternalLaw",
    "Finding",
    "Int",
    "Kernel",
    "LeanEnvironment",
    "LeanLibrary",
    "LeanTheorem",
    "LinearOperator",
    "Matrix",
    "NumericalReport",
    "Obligation",
    "Optimization",
    "PipelineReport",
    "Predicate",
    "Program",
    "Proof",
    "Random",
    "Real",
    "Report",
    "Session",
    "Sort",
    "Space",
    "SymmetricMatrix",
    "Term",
    "Theorem",
    "Trial",
    "Vector",
    "__version__",
    "assume",
    "audit",
    "capture",
    "certify_injectivity",
    "check_certificate",
    "check_numerics",
    "columns",
    "conjectures",
    "contract",
    "diagonal",
    "discover",
    "equal",
    "evaluate",
    "evidence",
    "expect",
    "find_counterexample",
    "fold",
    "helper",
    "identity",
    "implements",
    "injective",
    "inv",
    "invertible",
    "jit",
    "moment",
    "optimize",
    "plan",
    "positive_definite",
    "positive_entries",
    "primitive",
    "refine",
    "register_rewrite",
    "scalar",
    "solve",
    "sort_of",
    "spec",
    "substitute",
    "sufficient_conditions",
    "sum",
    "theorem",
    "trace",
    "vector",
    "verified",
    "verify",
    "walk",
    "write_evidence",
    "zero",
]
