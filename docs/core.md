# The mathematical core

This is an internal construction API and the only representation of
mathematics in Axiom. Linear operators, contract predicates, captured
programs and source-parsed `@ax.spec` and `@ax.implements` functions are all
`axiom.core` expressions. The [scalar transfer example](../LIBRARY.md#replay-a-scalar-proof)
uses this API to check the implementation, reference and predicate together
in Lean. Calling a transform alone establishes no theorem.

## One expression carries its domain

```pycon
>>> from axiom.core import REAL, Binary, Constant, Require, Var, obligations
>>> from axiom.transforms import simplify

>>> x = Var("x", REAL)
>>> ratio = Binary("div", x, x)
>>> result = simplify(ratio)
>>> nonzero = Binary("ne", x, Constant(0))
>>> assert result == Require(nonzero, Constant(1))
>>> assert obligations(ratio) == obligations(result) == (nonzero,)

```

Division itself implies a nonzero denominator. There is no constructor
argument for overriding this requirement. Cancellation produces an explicit
`Require` node. Selecting its value child alone changes the expression and
cannot serve as a certificate for the parent. Interpreters consume the root,
including conditions, and must reject unrecognized nodes. For any proposed
rewrite, check the source and target domains and equality on that domain
before using the result in a proof. Only trivial real identities are proposed
today. Partial operands are retained when cancellation would erase their checks.

## Module responsibilities

| Owner | Module | Contract |
|---|---|---|
| Coordinator | `core/types.py` | Scalar, shape, symmetry, operator-space and shared probability-space rules |
| Coordinator | `core/expressions.py` | Immutable value and predicate nodes with inferred sorts |
| Graph implementer | `core/traversal.py` | Memoized bottom-up traversal, once per shared node |
| Scope implementer | `core/bindings.py` | Lexical scope, traversal, rebuilding and substitution |
| Domain implementer | `core/obligations.py` | Ordered checks derived from nodes, including strict lets |
| Rewrite implementer | `transforms/simplify.py` | Pure, domain-preserving rewrite proposals |
| Coordinator | `core/operators.py` | Linear operators on named spaces and the real entry of a 1 × 1 operator |
| Coordinator | `core/arrays.py` | Literal indexing, transposes, calls, tuples and moment statements of source programs |

The obligations layer depends on binding and traversal. Both use the
expression layer, which depends on types. Use `fold(root, step)` and
`rebuild(node, children)` from `axiom.core` to visit a graph and revalidate
rewritten nodes. The traversal memo is local to a single pass. The core
depends only on the standard library. Transforms depend on core. Operator
expressions are core nodes of sort `Linear(codomain, domain)`, so `fold`,
`walk` and `substitute` treat them like any other expression.
No layer here imports Lean, NumPy or the source parser. Public decorators,
source locations, status, diagnostic text and cache keys belong to the
surrounding pipeline. A frontend must retain source spans per occurrence,
including identical subexpressions at different locations.

## Construction and binding

There are two kinds of leaf. A `Var` is a bound input whose identity is the
instance, so two variables with the same name are different. An operator
symbol such as `LinearOperator("A", X, Y)` is a free constant that compares by
structure, so two symbols with the same name and spaces denote one operator.
`substitute(expr, mapping)` accepts either kind as a key, replaces matches
simultaneously, preserves sorts and rejects capture by a binder.

Use `Var(name, sort)`, `Constant(value, sort=REAL)`, `Unary(op, arg)`,
`Binary(op, left, right)`, `Power(real_base, natural_exponent)`, `Require(condition, value)`, `Let(var, value, body)`
and `Quantifier(kind, var, body)`. All are expressions. Predicates have sort
`BOOL`. Python equality compares structure. Construct a mathematical equation
with `Binary("eq", a, b)`. Never branch on a symbolic value.

- Reuse the same variable object for the same binding. Two fresh objects with
  the same spelling are distinct. Types are part of the binding. The frontend
  must create a fresh variable per lexical declaration. Backends assign stable
  IDs in binder order, never by address or display name.
- `free_vars(expr) -> frozenset[Var]` includes conditions. A let binds only
  its body. `substitute(expr, target, value) -> Expr` rejects sort changes and
  capture. It performs syntactic substitution only. Use a strict let for an
  evaluated argument that could be unused or evaluated more than once.
- `obligations(expr) -> tuple[Expr, ...]` preserves occurrence order, including
  duplicates. Every returned predicate must hold. For either quantifier,
  **the body must be defined throughout the quantified domain**. Thus
  `exists x, 1/x = 0` requires `forall x, x != 0` before its truth is considered.
  This conservative rule also excludes `exists x, 1/x = 1` over all reals.
  A future restricted-domain existential needs a separate specification.
- Random sorts share one `ProbabilitySpace()` instance per theorem. Random
  expressions retain their space through predicates, binders, requirements and
  expectations. Combining different spaces raises a type error. Random
  inputs are assumed integrable as in the [semantics](semantics.md).
  Products are not presumed integrable. Expectation creates an explicit
  integrability goal for its operand.

```pycon
>>> from axiom.core import ProbabilitySpace, Random, Unary, Vector

>>> space = ProbabilitySpace()
>>> shape = Vector("n")
>>> noise = Var("noise", Random(shape, space))
>>> signal = Var("signal", shape)
>>> data = Binary("add", signal, noise)
>>> mean = Unary("expect", data)
>>> assert mean.sort == shape
>>> assert obligations(mean) == (Unary("integrable", data),)

```

## Scalar interfaces

Start with one scalar expression and its supplied ordered variables. The
coordinator owns these signatures. Changes go through review before dispatch.

| Consumer | First interface | Independent check |
|---|---|---|
| Python | `frontends/python.py: lower(fn, parameters: tuple[Var, ...]) -> Expr` | A discarded quotient survives in a strict let. Calls that cannot preserve their contract fail closed. |
| Exact | `backends/exact.py: evaluate(expr: Expr, values: Mapping[Var, Fraction]) -> Union[Fraction, bool]` | Compare to hand-computed fractions. Undefined inputs raise a domain error even after cancellation. |
| Lean | `backends/lean.py: render(expr: Expr, parameters: tuple[Var, ...]) -> str` | Render a closed definition with all domain goals, check against a separately written proposition, and reject missing parameters. |

These interfaces cover scalars and symbolic vectors. The source verifier
behind `@ax.spec` and `@ax.implements` lowers a larger fragment with
`frontends/python.py: lower_program`, which builds each node and evaluates it
at once with the interpreter in `backends/interpret.py`. That interpreter
produces Lean terms, exact values, JAX arrays or operator expressions, and
evaluates the cached program again for calls and kernels. Each statement is a
strict `Let`, and later uses share the statement's node. Before extending
either fragment, specify a typed node, its sort rule, source mapping, binding
behavior, domain and consumer tests. Unsupported operations must fail
explicitly. See the
[team workflow](../workflows/foundations/README.md) for the approval process.
