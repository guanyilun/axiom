"""Use a weighted energy identity inside a regression objective."""

# ruff: noqa: F821
import axiom as ax


@ax.spec
def energy(w: ax.Vector["n"], r: ax.Vector["n"]):
    return ax.sum(w * r**2)


@ax.implements(energy)
def weighted_dot(w, r):
    return (w * r) @ r


@ax.spec
def loss(x: ax.Vector["n"], y: ax.Vector["n"], w: ax.Vector["n"], t: ax.Real):
    return ax.sum(w * (y - t * x) ** 2) + t**2


@ax.implements(loss)
def residual_loss(x, y, w, t):
    r = y - t * x
    return ax.sum(w * r**2) + t**2


if __name__ == "__main__":
    import numpy as np

    rule = ax.register_rewrite(weighted_dot)
    kernel = ax.jit(residual_loss, rules=(rule,), verify=True)
    args = (np.arange(3.0), np.array([1.0, 3.0, 5.0]), np.ones(3), 2.0)
    print(kernel.plan.rules, kernel.rewrite_proof.status)
    print(float(kernel(*args)), kernel.audit([args]).numerical.status)
