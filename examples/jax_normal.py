"""Apply a normal operator without materializing its normal matrix."""

import axiom as ax
from examples.mapmaker import P, W, m


@ax.spec
def dense(P, W, x):
    return (P.T @ W @ P) @ x


@ax.implements(dense)
def apply_normal(P, W, x):
    return P.T @ (W @ (P @ x))


if __name__ == "__main__":
    import numpy as np

    kernel = ax.jit(apply_normal, P, W, m, verify=True)
    args = (
        np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        np.diag([1.0, 2.0, 3.0]),
        np.array([[1.0], [2.0]]),
    )
    print(kernel(*args))
    print(kernel.audit([args]))
