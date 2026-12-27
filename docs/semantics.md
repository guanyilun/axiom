# Axiom semantics (v1)

This document defines the mathematical meaning of values, bindings,
partiality, source locations, equality, guards, proof artifacts and public
compatibility. Generated Lean implements these meanings; it does not define
them. Parts of it are a target: structured source spans, proof artifacts and
Lean-checked composition are not yet available on every verification path.
Section 8 lists fixtures that pin down each meaning.

## 1. Values and types

### 1.1 Exact scalar reals

A `Real` is an exact mathematical real number. Python `int` and `float`
literals denote exact values: an integer is its integer value, and a float is
the exact binary rational denoted by the Python float, not its shortest
decimal spelling. Negative literals are unary negation of the corresponding
exact value. There is no rounding, overflow, NaN or infinity in this sort.

### 1.2 Shapes

A shape is `(dims, symmetric, complex)` with the following constructors. All are real
except those whose name starts with `Complex`.

- `Real`: `dims = ()`, not symmetric.
- `Vector[n]`: `dims = (n,)`. `n` is either a positive Python integer or the
  name of a size, an identifier such as `"n"`, or `"n // k + c"` with literals
  `k >= 1` and `c >= 0`. That denotes the natural number `floor(n / k) + c`. Two
  named sizes are equal if their normal forms are the same text.
- `Matrix[m, n]`: `dims = (m, n)`. Both dimensions are positive Python
  integers, or both are named sizes.
- `SymmetricMatrix[n]`: `dims = (n, n)`, symmetric. `n` must be a positive
  Python integer; symbolic symmetric matrices are not admitted.
- `Complex`, `ComplexVector[n]`, `ComplexMatrix[m, n]`: as the real ones, with
  complex numbers. Dimensions are names of sizes. A complex input denotes an
  arbitrary complex number, and an operation on a real and a complex operand
  first converts the real one.
- `anp.fft.fft`, `ifft`, `rfft` and `irfft` denote the sums in [Fourier transforms](functions.md#fourier-transforms).
  That the FFT which runs computes them is assumed, as for `sin` and `@`.

Any other `dims` value, including zero or negative dimensions, is rejected before
verification. Counts must be positive integers; booleans
are not integers for this purpose. An annotation may be written as a shape
object or as one of the supported postponed annotation strings. Annotation
strings are parsed as data, never evaluated.

An input occurrence denotes a fresh independent real variable, except that
the mirrored entries of a `SymmetricMatrix` are the same variable: for
indices `j < i`, entry `[i, j]` is the variable already created for `[j, i]`.
Input aliasing is therefore not inferred from Python object identity; it is
declared by shape. Symbolic vector entries are indexed by the shared symbolic
length.

### 1.3 Linear spaces and operators

`Space(name)` is a nonempty named vector space. `DirectSum(name, left, right)` is a
space together with an ordered direct sum of two spaces. `LinearOperator`
(name, domain, codomain) is an atomic linear map. An expression has a domain
and a codomain and is built only from the operations `var`, `id`, `zero`,
`inv`, `mul`, `add`, `sub`, `transpose` and `columns`. The typing rules are:

- `id(s)` and `zero(s, s)` are endomorphisms of `s`; `zero(d, c)` maps `d` to
  `c`.
- `A @ B` (`mul`) is admitted only when `A.domain == B.codomain`; its domain
  is `B.domain` and its codomain is `A.codomain`.
- `A + B` and `A - B` require equal domains and equal codomains and preserve
  them.
- `A.T` swaps domain and codomain.
- `inv(A)` requires `A.domain == A.codomain`; it is partial and records `A` as
  a definedness obligation.
- `columns(A, B)` requires equal codomains; its domain is the ordered direct
  sum of `A.domain` and `B.domain` and its codomain is their common codomain.

`solve(A, B)` means `inv(A) @ B`. `trace(fn, *inputs)` is a construction
helper: it calls `fn` once with the supplied expressions and requires an
expression result. Expressions are immutable. Using an expression as a Python
truth value raises `TypeError`; it never performs an implicit comparison.

## 2. Source language, bindings and calls

### 2.1 Source-backed programs

A program is read from the source of one ordinary Python function. The
function must not be wrapped, must have exactly one function definition with
the same name, and must have a body ending in `return`. It may have positional
parameters only, with no defaults, keyword-only parameters, `*args` or
`**kwargs`. At most the declaration decorator is present. A leading docstring
is ignored. Statements before the final return must be straight-line local
assignments of one name, or of a tuple of names to the results of a loop, and
definitions of functions passed to `lax.cond`, `lax.fori_loop`, `lax.scan`,
`lax.while_loop` or `ax.vmap`, which follow the same rules. Python's `if`, `for`
and `while`, side effects, exceptions and arbitrary expression statements are
outside the source subset.

`@ax.spec` and `@ax.implements` preserve ordinary Python calls.
Verification of these declarations reads source without executing the body.
The separate operator tracing interface in section 1.3 executes a function
on symbolic inputs.

### 2.2 Source locations

The parsed source unit is the function source returned by Python source
inspection after removing common indentation. Every AST node has a source
span `(source_id, start_line, start_col, end_line, end_col)`. `source_id` is
the SHA-256 of the UTF-8 source unit; line numbers are 1-based in that unit
and columns are the Python AST convention (0-based UTF-8 offsets).

Every expression, assignment, guard and obligation synthesized from a node
carries the span of the syntax that created it. A synthesized definedness
obligation for `a / b` carries the span of that division; an obligation for
`inv(A)` carries the span of that inverse node. A call expression carries both
the callee span and the call span. A child proof retains its own source unit
and spans. If source or a span cannot be obtained, compilation is unsupported;
no guessed line number is allowed.

The existing public diagnostics are strings. Adding the structured span to a
diagnostic or artifact is additive; the string diagnostic still names the
unsupported construct and remains within `Report.diagnostics`.

### 2.3 Bindings and evaluation

Parameters are bound by position to the lowered input values. Local
assignments are evaluated in source order and bind the assigned name to the
already-lowered expression. Later assignments to the same name shadow earlier
ones. A name lookup uses the local environment first, then the function's
global and nonlocal closure values. A global or nonlocal `int`, `float` or `complex`,
also as an attribute of an imported module, is replaced by the number it stands for when
the source is read if it is finite. Annotation strings are data, not code, and
are never evaluated.

Only direct positional calls without keywords are supported. Calls in a
`@spec` body may target `@spec` functions. Calls in an implementation may
target `@spec` functions and decorated implementations. A decorated helper is
compiled as a separate dependency and its precondition is an obligation at
every call. A function defined inside the body is part of its source: a call binds each
computed argument with a strict `Let` and then reads the function's body. In the
`@spec`/`@implements` route an undecorated Python helper from outside the body, a method,
an external function or an opaque call is unsupported; it is not guessed or inlined.
An `@ax.verified` program on numbers and arrays may call an undecorated function whose
source is available. Its body is read in the scope of its own module and closure, with the
same rules as a function defined inside the program.
Recursive calls are rejected unless a future induction rule is supplied.

The Axiom construct `ax.sum` is recognized only when it resolves to the
imported `axiom` module. It reduces a finite tuple or symbolic vector to its
total. Ordinary
Python comprehension, mutation, indexing with computed indices and dynamic
lengths are not part of the source subset. Literal indices are
constant integers and count from the end if negative. They must be in bounds:
for an axis with a named size this is a condition of the program, where JAX would
read the nearest entry or leave out an update. `x.at[index].set(v)` is a copy of
`x`; the entry it replaces is still evaluated. A slice takes literal bounds, which may be negative, and
a literal step, and must keep at least one entry. The functions of
`axiom.shapes`, such as `anp.reshape` and `anp.concatenate`, take literal sizes,
axes and shifts and move entries of fixed-size arrays in row-major order. Every
operand is evaluated in full, so the conditions of an entry a slice leaves out
are still required. Vectors use one-dimensional transpose semantics; a
fixed matrix transposes rows and columns.

## 3. Equality and comparisons

Equality is mathematical equality of exact values, not Python object or
expression-structure equality. Two scalar outputs are equal when their exact
real values are equal. Two fixed array outputs are equal when every entry is
equal and the shapes agree; equality is decomposed pointwise. A shape mismatch
is unsupported, not a false equality.

Source-backed real predicates accept comparisons using `>`, `>=`, `<`, `<=`,
`==` or `!=`, chained (`0 < x < 1`) or joined by `and`. Vector means use
componentwise comparisons. The translator may normalize greater-than
comparisons by swapping operands. Each part of a conjunctive precondition is
a separate hypothesis. `or` and `not` are unsupported. Traced conditions join
comparisons with `&`, as NumPy does.

A size is a positive integer or a name, as in `ax.Vector["n"]` and
`ax.Matrix["m", "n"]`. A claim with names holds for every choice of natural
numbers for them, including 0, with equal names equal. A matrix has two names or
two integers. Shapes must agree by name, and only scalars broadcast.

In a captured program, and in source programs over arrays with named sizes, a
comparison of vectors gives one truth value per entry, and a scalar operand is
compared with every entry. `&`, `|` and `~` act per entry. `anp.all` of a
condition holds when every entry satisfies it, so it holds for `n = 0`;
`anp.any` holds when some entry does, so it fails for `n = 0`. A guard must be
one truth value: write `anp.all(x > 0)`, not `x > 0`. A partial function of a
vector, such as `anp.log(x)` or `c / x`, is defined when its condition holds at
every entry. `where` evaluates both branches, so each must be defined at every
entry whichever is selected.

`lax.cond(p, f, g, *operands)` evaluates `p` and the operands, then only the
selected function. It is defined when they are, `f` is defined at the operands
if `p` holds, and `g` is if `p` fails. The condition is one truth value and both
branches return the same sort.

`lax.fori_loop(0, x.shape[0], f, s)` is the state after `s = f(i, s)` for
`i = 0, ..., n - 1`, and is `s` for `n = 0`. States are real numbers or arrays with
named sizes, and `i` is an integer that acts as a real number in arithmetic. The loop is defined when
`s` is and when every step is defined at the state it starts from, even if the
next step ignores its result. `lax.scan(f, s, x)` is the same loop over the
entries of `x`. Its outputs form a vector and are evaluated even if the program
drops them. A loop with literal bounds means its steps written one after the
other. A loop invariant is part of the proof, not of the claim: it never changes
what `PROVED` means.

`ax.vmap(f)(X)` is the array whose row `i` is `f(X[i])`. It is defined when `f` is
defined at every row, so for no rows it always is. A function with `@ax.spec` or
`@ax.implements` stands for its body: its guard is not assumed, and what the body
needs must be proved for the rows. A stack of matrices, such as
`ax.Matrix["f", "m", "n"]`, is a function of three indices, and its row `i` is a matrix.

`lax.while_loop(p, f, s)` is the first of `s`, `f(s)`, `f(f(s))`, ... at which `p`
fails. It is defined when `s` is, when `p` fails after some finite number of
steps, when `p` is defined at every state up to that one and when `f` is defined
at every state before it. Whether the loop stops is a claim about real
arithmetic: a floating-point run can take another number of steps or not stop. A
quantity given as `decreases` is part of the proof, not of the claim.

In the separate traced operator and
integer contract APIs use `ax.equal` for an equality predicate.

The equality goal of an implementation check is pointwise equality between the
specification result and the implementation result on the implementation
domain. A theorem predicate is evaluated at the specification result; when
theorem transfer is requested, the theorem domain must also imply the
implementation guard and the implementation result must equal the
specification result.

## 4. Partiality and guards

Partial operations do not acquire an arbitrary value. Every division `a / b`
creates the obligation `b != 0`; every `inv(A)` creates the obligation that
`A` is invertible. The obligation is retained even when later algebraic
cancellation or an identical formula would make the expression look total.
A proof is accepted only when its domain assumptions, including the
implementation guard, imply every obligation. Definedness of both the
reference and implementation sides is checked on their applicable domains.

A guard is a source-backed predicate over a prefix of the implementation
inputs. It must return one condition, as described in section 3, and must be total: lowering the guard
must create no partiality obligation. If it does, compilation is unsupported.
The guard's arguments are positional; it cannot consume more inputs than the
implementation has. For an implementation theorem the meaning is
`G(x) -> f(x) = g(x)`, with all definedness obligations proved under `G`.
For a theorem domain `D`, transfer requires the additional implication
`D(x) -> G(x)`. A stronger domain that implies the guard is admissible; the
unrestricted domain works only for a universally valid guard.

Guards are not allowed to use a comparison as a Python branch. They may use the
same supported straight-line exact arithmetic and direct calls as other
predicates, provided they are total. Section 3 says how conditions combine.

## 5. Verification meaning and statuses

### 5.1 Implementation and specification checks

Given a guard `G`, implementation `f`, reference `g`, input shapes and
postcondition `P`, the requested mathematical theorem is the conjunction of:

` G(x) -> g(x)` is defined,
` G(x) -> f(x)` is defined,
` G(x) -> f(x) = g(x)`, and
` G(x) -> P(x, g(x))` when a postcondition is supplied.

All free input entries are universally quantified, mirrored symmetric entries
share a variable, symbolic vector length is universally quantified, and any
declared extra postcondition scalars are universally quantified. Integer and
real guards are assumptions of the implication, never globally true facts.

Status meanings are:

- `PROVED`: the complete obligation, including dependencies, was checked.
- `REFUTED`: a counterexample was checked for the whole obligation.
- `UNKNOWN`: no accepted proof and no checked refutation. An unproved
  dependency leaves its caller `UNKNOWN` even if the caller's own algebra would
  pass.
- `UNSUPPORTED`: source was unavailable, or the syntax, shape, annotation,
  guard, call or conversion is outside this specification.

The optional refutation search is deliberately limited. It is attempted only
when the task has no symbolic vector variable, no assumptions, no candidate
reference expression and no disequality goal. It tests one deterministic
assignment giving the first variable 1, the next 2, and so on. A successful
negative check creates a `REFUTED` report with the corresponding labelled
input; failure of that one assignment proves nothing and leaves `UNKNOWN`.

### 5.2 Theorem claims

`ax.Theorem(spec=s, requires=D, ensures=P)` constructs an immutable claim;
construction performs no proof. The reference must be an `@ax.spec` function.
The optional domain predicate D defaults to true. P takes the inputs, result
and optional universally quantified real scalars t. The exact claim is

    ∀ x t, D(x) → defined(g(x)) ∧ defined(P(x,g(x),t)) ∧ P(x,g(x),t).

For example, an unconditional claim that g(x) = x/x equals one still
requires x ≠ 0 for every x. Cancellation cannot prove definedness.

`claim.on(f)` creates a new claim with implementation `f`; `f` must be an
`@ax.implements` of the same specification. It adds the implementation theorem
and, unless the implementation guard is the theorem guard itself or is absent,
the domain-coverage obligation `D(x) -> G_f(x)`. If the implementation proof fails,
the transferred claim is not proved. A cached reference proof never rescues
an implementation or coverage failure.

## 6. Public compatibility and status names

The public import surface remains those names documented in `LIBRARY.md`,
including: `theorem`; `spec`, `Theorem`,
`implements`, `Real`, `Vector`, `Matrix`, `SymmetricMatrix`, `Complex`,
`ComplexVector`, `ComplexMatrix`, `sum`; `verify`,
`Session`, `Report`, `PipelineReport`; `Int`, `contract`, `verified`,
`Component`, `equal`, `invertible`; `Space`, `LinearOperator`, `trace`,
`identity`, `zero`, `columns`, `inv`, `solve`; `evaluate`,
`certify_injectivity`, `check_certificate`; `check_numerics`, `audit`,
`NumericalReport` and `Audit`. Decorator behavior follows §2.1.

The existing meanings of statuses are preserved. In addition to section 5:

- Predicate `contract.check` uses `CHECKED`, `REFUTED`, `UNDEFINED` and
  `OUTSIDE_PRECONDITION`; grid search never proves a universal claim.
- Explicit pipeline verification uses `PROVED`, `CONDITIONAL` and `UNKNOWN`;
  `ASSUMED` marks an implementation explicitly supplied as `None`.
- Numerical reports are separate from formal reports and use `PASSED`,
  `FAILED` and `OUT_OF_DOMAIN`.
- A numerical pass covers only sampled executions; it is not a universal
  rounding or floating-point error theorem.

Existing operator/integer routes remain available through adapters and are
identified as legacy during migration. No legacy route may be silently
reinterpreted as a new formal theorem. A conversion that is not specified is
reported as unsupported.

## 7. Proof artifact and cache contract

A checked proof produces an immutable artifact. Its canonical JSON schema is
versioned as `axiom-proof-artifact/1`; all hashes are lowercase SHA-256 of
the UTF-8 bytes of the named value. The required fields are:

- `schema`: the literal `axiom-proof-artifact/1`.
- `claim_id`: a stable identifier for the exact claim.
- `kind`: `implementation`, `specification` or `transfer`.
- `statement`: the exact universal statement, including sorts, binders,
  assumptions, definedness obligations and conclusion.
- `assumptions`: ordered binder/assumption entries with stable identities.
- `obligations`: ordered definedness, guard, integrability and equality
  obligations, each carrying its source span.
- `children`: ordered child references, each with the child statement hash,
  application site and the dependency occurrences for which it was used.
- `semantics`: the semantic version and the list of supported constructs.
- `source`: source-unit hashes and the source spans of emitted nodes.
- `toolchain`: Lean project/toolchain identity, Mathlib revision and build
  identity, and translator/backend version.
- `lean_source`: replayable Lean source for the statement and proof.
- `status`: the public status.
- `axioms`: the exact axiom list reported for the proof, with no unapproved
  axioms; `sorry` or an extra axiom is not a proof.
- `dependency_uses`: the proof-term uses of child statements.

### 7.1 Canonical encoding for the first backend

Use UTF-8 JSON with unique string keys, sorted by Unicode code point, no
whitespace, no ASCII escaping of non-ASCII characters, and no trailing newline.
Use Python `json.dumps(value, ensure_ascii=False, sort_keys=True,
separators=(",", ":"), allow_nan=False)` on strings, arrays, objects, booleans,
integers and null only. Preserve array order. Use LF in generated Lean text.
Let H denote SHA-256 of these bytes in lowercase hex.

- `statement` is the closed Lean proposition as a string with all binders
  explicit, without theorem name or proof. Its hash is H(statement).
- `semantics` is {"version":"axiom-math/1","constructs":["real"]} for the
  scalar fragment. List additional construct names in sorted unique order.
- `assumptions` is an array of [binder ID, Lean type] string pairs.
  `obligations` entries are [kind, Lean proposition, span]. A span is the
  five-element array in §2.2. Use source order with children before parents.
- `source` entries are [source hash, array of spans]. `children` entries are
  [child claim ID, child statement hash, call span, array of occurrence IDs].
  `dependency_uses` entries are [occurrence ID, qualified Lean declaration].
  Assign string IDs by preorder starting at "0" separately for binders and uses.
- `toolchain` maps lean, mathlib, project, translator and backend to immutable
  revision or content hash strings. `lean_source` is a string. `axioms` is a
  sorted unique array of names. Only checked artifacts with status PROVED
  qualify for reuse.
- Compute `claim_id` as H of the object containing schema, kind, statement,
  assumptions, obligations, children, semantics, source and toolchain.
  Use H of the complete artifact for integrity. Recheck child identifiers,
  statements, proof uses and proof status before reuse. Logs and timestamps
  are external. For an encoding fixture, the object with keys b then a and
  respective values 2 and 1 must encode exactly as `{"a":1,"b":2}`.
  Its SHA-256 is `43258cff783fe7036d8a43033f830adfc60ec037382473548ac742b888292777`.

The independent check is against the meaning in this document: establish the
expected goal separately, import the certificate into a separately authored
Lean statement, typecheck that statement, inspect the final axiom list, and
remove a needed dependency to confirm the check actually fails. Lean cannot
prove that a translator correctly represents the Python program.

## 8. Exact interface fixtures

The following fixtures specify input meanings and expected results. They are
independent of the spelling of generated Lean.

### 8.1 Shape and symmetry fixture

```python
import axiom as ax

@ax.spec
def quadratic(b: ax.Vector[2], D: ax.SymmetricMatrix[2]):
    return b.T @ D @ b

@ax.implements(quadratic)
def expanded(b, D):
    x = b[0]
    y = b[1]
    return D[0, 0] * x**2 + 2 * D[0, 1] * x * y + D[1, 1] * y**2
```

Input meaning: `b` has independent entries `(x, y)`; `D` has independent
entries `(D00, D01, D11)` with `D10 = D01`. The universal statement is:
for every `x, y, D00, D01, D11` in the reals, the two returned polynomials
are equal. Expected public result: `PROVED`. During symbolic lowering a symmetric-matrix callee requires structurally mirrored argument entries. Ordinary Python calls do not enforce this.

### 8.2 Guarded division fixture

```python
def positive(x):
    return x > 0

@ax.spec
def normalized(x: ax.Real):
    return x / x

@ax.implements(normalized, requires=positive)
def normalized_impl(x):
    return 1
```

Input meaning: for every real `x` satisfying `x > 0`, the denominator `x` is
nonzero, `x / x` is defined and equals `1`. The theorem has assumption `x > 0`,
generated nonzero obligation `x != 0`, and equality `x / x = 1`.
Expected result: `PROVED`. The denominator obligation is present even if the
implementation is changed to `return x / x`.

Without `requires=positive`, `x = 0` is outside the reference domain and the
nonzero obligation is not established; the expected status is `UNKNOWN`, not
`PROVED` (the search does not refute this because the task contains a
disequality obligation). A guard `x > 0` is admissible because it returns one
total comparison. A guard containing a division is not admissible.

### 8.3 Unsupported-call fixture

```python
def helper(x):
    return x + 1

@ax.spec
def target(x: ax.Real):
    return helper(x)

@ax.implements(target)
def target_impl(x):
    return x + 1
```

The call to `helper` is an undecorated Python function from outside the body, not a
`@spec` or a decorated implementation. It is not inlined or guessed. `ax.verify(target_impl)`
returns `UNSUPPORTED` with the source diagnostic
`call needs @ax.spec or @ax.implements`. An attribute or external call that
does not resolve to a recognized direct Axiom function gives an unsupported
diagnostic of the form `expected a direct call to an Axiom function`.

### 8.4 Theorem and guarded square fixture

```python
@ax.spec
def square(x: ax.Real):
    return x**2

def nonnegative(x, result):
    return 0 <= result

def positive(x):
    return x > 0

@ax.implements(square, requires=positive)
def product(x):
    return x * x

bound = ax.Theorem(spec=square, ensures=nonnegative)
```

The specification claim is `0 <= x**2` for every real `x`, and is expected to
be `PROVED`. The implementation theorem is `x > 0 -> x*x = x**2`, also
expected to be `PROVED`. The unrestricted transfer `bound.on(product)` has
the coverage obligation `x > 0` for every real `x`; that obligation fails and
the transfer is not `PROVED`. If the theorem has a stronger domain predicate
that implies `x > 0`, and that domain is itself total and admissible, the
same transfer can be proved. A cached proof of the reference claim cannot
repair the failed coverage obligation.

### 8.5 Operator and predicate-interface fixture

```python
X = ax.Space("X")
Y = ax.Space("Y")
A = ax.LinearOperator("A", X, X)
B = ax.LinearOperator("B", Y, X)
result = ax.solve(A, B)
```

The expression has domain `Y`, codomain `X`, and definedness obligation that
`A` is invertible. The checking claim `invertible(A) -> A @ result = B` is the
intended linear-solve contract. For a concrete `3 x 2` SymPy matrix
`A = [[1, 0], [0, 1], [1, 1]]`, `certify_injectivity(A)` returns a
certificate with kind `left_inverse`, and `check_certificate(A, certificate)`
is true.

For the integer predicate route, the fixture `reverse_index(i, n) = n - 1 - i`
with `valid(i, n) = (0 <= i, i < n)` and
`reversed_position(i, n, j) = (0 <= j, j < n, equal(i + j, n - 1))` has
the counterexample `{'i': 0, 'n': 2}` for the implementation that returns `i`
and fails the equation. This route uses mathematical integers and its grid
search supplies examples but never proves a universal statement.

### 8.6 Pipeline and numerical fixtures

An explicit component chain `increment(x) = x + 1` followed by
`decrement(y) = y - 1`, with `decrement` requiring `y > 0`, has the composition
requirement that the increment guarantee imply the decrement precondition.
With the pipeline assumption `x >= 0`, the chain is expected to be `PROVED`;
removing that assumption leaves the composition unjustified. If one component
implementation is replaced by `None`, the component is recorded as `ASSUMED`
and an otherwise valid composition is `CONDITIONAL`, not `PROVED`.

For `x = w = np.ones(2)` and `y = np.array([t - 1, t + 1])`, the exact
objective `Q(t) = sum_i w_i (y_i - t x_i)^2` is `2` for every real `t`. The
expanded and residual-first implementations both satisfy the exact formal
claim. The numerical gate compares each sampled output with exact rational
evaluation of the reference using `abs(computed - expected) <= atol +
rtol * abs(expected)`, with defaults `atol = 0`, `rtol = 1e-12`. A finite
sample pass is `PASSED`; out-of-domain input gives `OUT_OF_DOMAIN`; a
nonfinite output or violated tolerance gives `FAILED`. These statuses are
separate from the formal proof status.

## 9. Trust boundary

The Python parser, translator, dependency linkage and interpretation of the
specification are trusted. Lean checks the exact generated statement and its
proof, not the claim that the translation is faithful. Runtime inputs are
unchecked, and the formal result gives no rounding, machine-overflow or
general IEEE guarantee. Numerical agreement is separate evidence.

If a fact needed to connect a Python source expression to its mathematical
meaning is not specified here or cannot be obtained from the supplied source,
the implementation must return `UNSUPPORTED` rather than silently choose a
meaning.
