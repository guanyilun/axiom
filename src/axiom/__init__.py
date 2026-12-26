"""Mathematical contracts, formal verification and exact numerical checks."""

from importlib.metadata import version as _version

from .array_ops import sum
from .capture import Program, capture
from .claims import Theorem
from .contracts import (
    Contract,
    ExternalLaw,
    Int,
    Predicate,
    contract,
    equal,
    injective,
    invertible,
    positive_definite,
    positive_entries,
    positive_semidefinite,
    theorem,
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
from .equivalence import (
    Complex,
    ComplexMatrix,
    ComplexVector,
    Matrix,
    Real,
    SymmetricMatrix,
    Vector,
    implements,
    spec,
)
from .exact import certify_injectivity, check_certificate, evaluate
from .frontends.loops import vmap
from .helpers import helper
from .lean import Obligation, Report
from .libraries import LeanEnvironment, LeanLibrary, LeanTheorem
from .modular import Component, PipelineReport, Session, primitive, verified
from .packages import Lemma, Package
from .tools.compilation import Kernel, jit
from .tools.discovery import (
    Finding,
    conjectures,
    discover,
    refine,
    sufficient_conditions,
)
from .tools.evidence import evidence, write_evidence
from .tools.numerics import Audit, NumericalReport, audit, check_numerics
from .tools.optimization import Optimization, Trial, optimize
from .tools.outside import Comparison, OperatorCheck, check_against, check_operator
from .tools.proposals import Proof
from .tools.rewrites import register_rewrite
from .tools.transformations import plan
from .tools.witness import find_counterexample
from .verification import verify

__version__ = _version("axiom-prototype")

__all__ = [
    "Audit",
    "Comparison",
    "Complex",
    "ComplexMatrix",
    "ComplexVector",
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
    "Lemma",
    "LinearOperator",
    "Matrix",
    "NumericalReport",
    "Obligation",
    "OperatorCheck",
    "Optimization",
    "Package",
    "PipelineReport",
    "Predicate",
    "Program",
    "Proof",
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
    "audit",
    "capture",
    "certify_injectivity",
    "check_against",
    "check_certificate",
    "check_numerics",
    "check_operator",
    "columns",
    "conjectures",
    "contract",
    "diagonal",
    "discover",
    "equal",
    "evaluate",
    "evidence",
    "find_counterexample",
    "fold",
    "helper",
    "identity",
    "implements",
    "injective",
    "inv",
    "invertible",
    "jit",
    "optimize",
    "plan",
    "positive_definite",
    "positive_entries",
    "positive_semidefinite",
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
    "vmap",
    "walk",
    "write_evidence",
    "zero",
]
