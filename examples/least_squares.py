"""Check a weighted quadratic and its minimizer in exact real arithmetic."""
# ruff: noqa: F821 -- "n" denotes a symbolic length in Axiom annotations.

import axiom as ax


@ax.spec
def objective(x: ax.Vector["n"], y: ax.Vector["n"], w: ax.Vector["n"], a: ax.Real):
    return ax.sum(w * (y - a * x) ** 2)


@ax.spec
def weighted_inner(a: ax.Vector["n"], b: ax.Vector["n"], w: ax.Vector["n"]):
    return ax.sum(w * a * b)


@ax.implements(weighted_inner)
def fused_inner(a, b, w):
    return (w * a) @ b


@ax.implements(objective)
def fast_objective(x, y, w, a):
    xx = fused_inner(x, x, w)
    xy = fused_inner(x, y, w)
    yy = fused_inner(y, y, w)
    return yy - 2 * a * xy + a**2 * xx


@ax.spec
def fit_spec(x: ax.Vector["n"], y: ax.Vector["n"], w: ax.Vector["n"]):
    return ax.sum(w * x * y) / ax.sum(w * x**2)


def positive(x, y, w):
    return ax.sum(w * x**2) > 0


def optimal(x, y, w, result, t):
    return objective(x, y, w, result) <= objective(x, y, w, t)


def orthogonal(x, y, w, result):
    return weighted_inner(x, y - result * x, w) == 0


minimum = ax.Theorem(spec=fit_spec, requires=positive, ensures=optimal)
normal_equation = ax.Theorem(spec=fit_spec, requires=positive, ensures=orthogonal)


@ax.implements(fit_spec, requires=positive)
def fit(x, y, w):
    numerator = fused_inner(x, y, w)
    denominator = fused_inner(x, x, w)
    return numerator / denominator


if __name__ == "__main__":
    session = ax.Session()
    for target in (
        fast_objective,
        minimum,
        normal_equation,
        minimum.on(fit),
        normal_equation.on(fit),
    ):
        report = session.verify(target)
        name = (
            target.ensures.__name__
            if isinstance(target, ax.Theorem)
            else target.__name__
        )
        print(name, report.status, report.dependencies)
        if report.status != "PROVED":
            raise RuntimeError(report.diagnostics)
