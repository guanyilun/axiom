"""Search for cancellation by increasing the common offset of two observations."""

import numpy as np

import axiom as ax
from examples.least_squares import fast_objective, fused_inner, objective


@ax.implements(objective)
def residual_objective(x, y, w, a):
    residual = y - a * x
    return fused_inner(residual, residual, w)


def cases():
    for power in range(13):
        offset = 10.0**power
        yield np.ones(2), np.array([offset - 1, offset + 1]), np.ones(2), offset


if __name__ == "__main__":
    for fn in (fast_objective, residual_objective):
        print(fn.__name__)
        print(ax.audit(fn, cases()))
