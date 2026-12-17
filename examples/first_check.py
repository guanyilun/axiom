"""Compare two ways to square the difference between nearby numbers."""

import axiom as ax


@ax.spec
def squared_difference(x: ax.Real, y: ax.Real):
    return (x - y) ** 2


@ax.implements(squared_difference)
def expanded(x, y):
    return x * x - 2 * x * y + y * y


@ax.implements(squared_difference)
def subtract_first(x, y):
    difference = x - y
    return difference * difference


if __name__ == "__main__":
    x, y = 100_000_001.0, 100_000_000.0
    for formula in (expanded, subtract_first):
        result = ax.check_numerics(formula, x, y)
        print(formula.__name__, formula(x, y), result.status)
