"""Test code that Axiom cannot read against a formula that it proves.

The code solves a linear system with Fourier transforms. The formula uses the matrix.
"""

from functools import wraps

import numpy as np

import axiom as ax

X = ax.Space("X")
N = ax.LinearOperator("N", X, X)
d = ax.vector("d", X)


def formula(N, d):
    return ax.solve(N, d)


solution = ax.capture(formula, N, d, requires=lambda N, d: ax.positive_definite(N))


def column(n):
    """The matrix couples each entry to its two neighbors, around a circle."""
    first = np.zeros(n)
    first[[0, 1, -1]] = 4.0, -1.0, -1.0
    return first


def matrix(n):
    return np.stack([np.roll(column(n), k) for k in range(n)], axis=1)


def fast(d):
    """The code to test: no matrix, and no loop."""
    spectrum = np.fft.rfft(column(len(d))).real
    return np.fft.irfft(np.fft.rfft(d) / spectrum, len(d))


def shifted(d):
    """A version with a mistake: the result moves by one entry."""
    return np.roll(fast(d), 1)


def on_cases(code):
    """The formula takes the matrix as well. The code knows it already."""
    return wraps(code)(lambda N, d: code(d))


if __name__ == "__main__":
    proof = ax.verify(solution, ensures=lambda N, d, x: ax.equal(N @ x, d))
    print("The formula solves the system", proof.status)

    rng = np.random.default_rng(1)
    cases = [(matrix(n), rng.integers(-5, 6, n).astype(float)) for n in (4, 7, 8)]
    for code in (fast, shifted):
        print(ax.check_against(on_cases(code), solution, cases, atol=1e-14))

    # At full size there is no matrix to compare with. The symmetry can be tested.
    signal = np.zeros(1_000_000)
    for code in (fast, shifted):
        print(ax.check_operator(code, signal, symmetric=True, semidefinite=True))
