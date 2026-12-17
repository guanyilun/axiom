"""Run with JAX_ENABLE_X64=1 to audit the compiled cancellation example."""

import axiom as ax
from examples.numerical_audit import cases, fast_objective, residual_objective

if __name__ == "__main__":
    for fn in (fast_objective, residual_objective):
        print(fn.__name__)
        print(ax.audit(fn, cases(), backend="jax", jit=True, dtype="float64"))
