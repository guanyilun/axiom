"""An exact GLS specification with diagonal weights and an optimized JAX plan."""

import axiom as ax
from examples.mapmaker import D, P, d, m, objective
from examples.normal_equations import least_squares

w = ax.vector("w", D)


def optimal(d, P, w, result, m):
    W = ax.diagonal(w)
    return objective(result, d, P, W) <= objective(m, d, P, W)


@ax.verified(
    requires=lambda d, P, w: (ax.positive_entries(w), ax.injective(P)),
    ensures=optimal,
    using=[least_squares],
)
def mapmaker(d, P, w):
    W = ax.diagonal(w)
    return ax.solve(P.T @ W @ P, P.T @ W @ d)


if __name__ == "__main__":
    import numpy as np

    kernel = ax.jit(mapmaker, d, P, w, forall=(m,), verify=True, optimize=True)
    args = (
        np.array([[1.0], [2.0], [4.0]]),
        np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        np.array([[1.0], [2.0], [3.0]]),
    )
    print(kernel.plan.rules)
    print(kernel(*args))
    print(kernel.audit([args], rtol=1e-6))
