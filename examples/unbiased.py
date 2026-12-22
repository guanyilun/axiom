"""Weighted least squares with integrable, mean-zero noise."""

# ruff: noqa: F821 -- "n" is the shared symbolic vector length.
import axiom as ax
from axiom.frontends.python import from_source
from examples.least_squares import fit_spec, positive
from examples.weighted_fit import weighted_fit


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


def implemented_unbiased():
    """Bind the claim to the same frozen estimator used for numerical lowering."""
    program = weighted_fit()
    guard = from_source(positive, program.inputs)
    return unbiased.on(program, against=fit_spec, requires=guard)


if __name__ == "__main__":
    report = ax.verify(implemented_unbiased())
    print(report.status)
    if report.status != "PROVED":
        raise RuntimeError(report.diagnostics)
