"""Weighted least squares with integrable, mean-zero noise."""

# ruff: noqa: F821 -- "n" is the shared symbolic vector length.
import axiom as ax
from examples.least_squares import fit_spec


@ax.spec
def observe(x: ax.Vector["n"], a: ax.Real, noise: ax.Vector["n"]):
    return a * x + noise


@ax.theorem
def unbiased(
    x: ax.Vector["n"], a: ax.Real, w: ax.Vector["n"], noise: ax.Random[ax.Vector["n"]]
):
    ax.assume(ax.sum(w * x**2) > 0)
    ax.assume(ax.expect(noise) == 0)
    y = observe(x, a, noise)
    return ax.expect(fit_spec(x, y, w)) == a


if __name__ == "__main__":
    report = ax.verify(unbiased)
    print(report.status)
    if report.status != "PROVED":
        raise RuntimeError(report.diagnostics)
