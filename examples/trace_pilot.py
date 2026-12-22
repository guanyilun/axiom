"""Executable architecture example. Trusted scalar fixtures only, no public API."""

from axiom.backends.exact import DomainError, evaluate
from axiom.backends.jax_program import build
from axiom.backends.lean import render
from axiom.core import REAL, Binary, Constant, Var, obligations
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.lean import run_lean
from axiom.numerical import ScalarPolicy, lower


def discard(x):
    _unused = x / x
    return 1


def ratio(x):
    return x / x


def main():
    import jax.numpy as jnp

    for fn in (discard, ratio):
        x = Var("x", REAL)
        program = capture(fn, (x,))
        body = program.body
        expected = (Binary("ne", x, Constant(0)),)
        for expr in (body, from_source(fn, (x,)).body):
            assert obligations(expr) == expected
            assert evaluate(expr, {x: -3}) == 1
            try:
                evaluate(expr, {x: 0})
            except DomainError:
                pass
            else:
                raise AssertionError("lost a singularity")

        proof = run_lean(
            render(body, (x,))
            + """
theorem pilot (x : ℝ) : (defined x ↔ x ≠ 0) ∧ (defined x → result x = 1) := by
  refine ⟨Iff.rfl, fun h => ?_⟩
  change x ≠ 0 at h
  simp [result, h]
#print axioms pilot
""",
            "pilot",
        )
        assert proof.status == "PROVED", proof.diagnostics
        executable = build(lower(program, ScalarPolicy()))
        for sample in [-3, 1, 0, -0.0, float("nan"), float("inf")]:
            valid, value = executable(jnp.float32(sample))
            assert bool(valid) == (sample in (-3, 1))
            if valid:
                assert float(value) == 1
        print(fn.__name__, "Lean proved the real claim. Six JAX cases passed.")


if __name__ == "__main__":
    main()
