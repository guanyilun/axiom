"""Compare mathematically equivalent kernels on a cancellation-sensitive case."""

import axiom as ax


@ax.spec
def expanded(x: ax.Real, y: ax.Real):
    return x**2 - 2 * x * y + y**2


@ax.implements(expanded)
def residual(x, y):
    return (x - y) ** 2


@ax.implements(expanded)
def baseline(x, y):
    return x**2 - 2 * x * y + y**2


if __name__ == "__main__":
    result = ax.optimize(
        baseline,
        rules=(ax.register_rewrite(residual),),
        cases=[(3.0, 1.0), (100003.0, 100002.0)],
        dtype="float32",
        rtol=0,
    )
    for trial in result.trials:
        print(
            trial.rules or ("baseline",),
            trial.proof.status,
            trial.audit.numerical.status if trial.audit else "SKIPPED",
            trial.median_ns,
        )
    print("Selected trial", result.selected)
