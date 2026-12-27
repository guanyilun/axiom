# The mathematical core

This is an internal construction API and the only representation of
mathematics in Axiom. Linear operators, contract predicates, captured
programs and source-parsed `@ax.spec` and `@ax.implements` functions are all
`axiom.core` expressions. The [scalar transfer example](captured-programs.md#replay-a-scalar-proof)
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

| Module | Contract |
|---|---|
| `core/types.py` | Scalar, shape, symmetry, operator-space and shared probability-space rules |
| `core/expressions.py` | Immutable value and predicate nodes with inferred sorts, including conditions per entry |
| `core/traversal.py` | Memoized bottom-up traversal, once per shared node |
| `core/bindings.py` | Lexical scope, traversal, rebuilding and substitution |
| `core/obligations.py` | Ordered checks derived from nodes, including strict lets |
| `core/predicates.py` | Symbolic integers and named predicates of operator contracts |
| `core/operators.py` | Linear operators on named spaces and the real entry of a 1 × 1 operator |
| `core/loops.py` | Loops over an axis of arrays with named sizes, and loops with a condition |
| `core/arrays.py` | Literal indexing, rearranged entries, transposes, calls and tuples of source programs |
| `transforms/simplify.py` | Pure, domain-preserving rewrite proposals |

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
and `Quantifier(kind, var, body)`. `Pointwise(name, args)` applies a function
registered in `axiom.ops`, such as `sqrt` or `where`, entrywise; its
definedness conditions come from the function's domain. `Entrywise(op, a, b)`
compares arrays, or connects conditions, at each entry. Its sort is `Mask`,
which no real operation accepts. `Unary("all", mask)` and `Unary("any", mask)`
turn a mask into one predicate, and a partial function of a vector requires
its condition at all entries. `condition(op, a, b)` chooses between
`Entrywise` and the scalar `Binary` from the operands. `Cond(p, a, b)` evaluates
only the branch p selects, so its obligations are `p → D(a)` and `¬p → D(b)`.
`Loop(index, states, stop, init, step, output)` runs `step` for each index
below `stop`, which is the `Length` of an axis with a named size or the index of
an enclosing loop, and returns `output` of the final states. A state is a real or an
array with named sizes. With `each=True` it
returns `output` at the start of every step instead: a vector, or for a predicate
whether it holds at all steps. The obligations of `step` are stated that way.
With `each=True` it can have no states. Its steps are then independent, as in
`ax.vmap`. `output` can also be a vector, which is a row of the result, and a predicate
per step gives a `Mask`. In Lean this is a function of the index.
`At(x, index)` is an entry of a vector, a row of a matrix, or a matrix of a `Stack`. The index has sort
`Below(size)`, which must name the size of the axis it reads.
`PutAt(x, index, value)` replaces that entry or row. `Full(value, sort)` is the
array with named sizes whose every entry is one real. `Eye(length)` is the identity matrix
of that size. `Unary("real", index)` is the index in arithmetic. `Rearrange(args, entries, shape)` builds a
fixed-size array from entries of its operands, all of which are evaluated.
`Length(array, axis=0)` is the size of an axis as a real. `Get(array, index)` and
`Put(array, index, value)` read and replace the entry of a vector or the row of a
matrix at a literal index. They add the obligation that the index is in range.
`Reduce(op, array,
axis, running)` combines the entries of an array with named sizes, along an axis
or all of them, by `sum`, `prod`, `max` or `min`. A running one keeps the result
after each entry. `max` and `min` add the obligation that there are entries. All
are expressions.
Predicates have sort
`BOOL`. Python equality compares structure. Construct a mathematical equation
with `Binary("eq", a, b)`. Never branch on a symbolic value.

`While(states, condition, init, step, output)` runs `step` while `condition`
holds and returns `output` of the first states where it fails. Its obligations
are nodes of the same loop: `kind="stops"` states that it ends, and
`kind="always"` that `output` holds at every states whose condition is evaluated.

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
- A `Random(value, space)` sort is a function of one outcome on a shared
  `ProbabilitySpace()`. Two random variables on the same space are jointly
  defined, not independent; no distributional assumption is implicit. Random
  expressions retain their space through predicates, binders, requirements and
  expectations. Combining different spaces raises a type error. Random inputs
  are integrable, componentwise for vectors. Products are not presumed
  integrable, so an expectation creates an explicit integrability goal for
  its operand. No public API constructs these claims yet.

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

Each interface takes one expression and its supplied ordered variables.

| Consumer | First interface | Independent check |
|---|---|---|
| Python | `frontends/python.py: lower(fn, parameters: tuple[Var, ...]) -> Expr` | A discarded quotient survives in a strict let. Calls that cannot preserve their contract fail closed. |
| Exact | `backends/exact.py: evaluate(expr: Expr, values: Mapping[Var, Fraction]) -> Union[Fraction, bool]` | Compare to hand-computed fractions. Undefined inputs raise a domain error even after cancellation. |
| Lean | `backends/lean.py: render(expr: Expr, parameters: tuple[Var, ...]) -> str` | Render a closed definition with all domain goals, check against a separately written proposition, and reject missing parameters. |

These interfaces cover scalars and symbolic vectors. The source verifier
behind `@ax.spec` and `@ax.implements` lowers a larger fragment with
`frontends/python.py: lower_program`, which builds each node and evaluates it
at once with the interpreter in `interpret.py`. That interpreter
produces Lean terms, exact values, JAX arrays or operator expressions, and
evaluates the cached program again for calls and kernels. Each statement is a
strict `Let`, and later uses share the statement's node. Before extending
either fragment, specify a typed node, its sort rule, source mapping, binding
behavior, domain and consumer tests. Unsupported operations must fail
explicitly.
