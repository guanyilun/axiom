"""Ordinary numerical functions, to measure how many kernels can be checked.

The list was fixed before the first run. SCOPE says which ones use only what the
check covers: arithmetic, functions of entries, reductions, matrix products,
entries and rows at literal positions, and rows of a matrix with ``ax.vmap``.
"""
# ruff: noqa: F821  "n" names a size.

import axiom as ax
import axiom.numpy as anp
from axiom import lax, nn

SIZES = {"n": 2000, "m": 300}
SCOPE, OUTSIDE = {}, {}


def claim(reference, implementation, requires=None, into=SCOPE):
    pair = ax.implements(ax.spec(reference), requires=requires)(implementation)
    into[implementation.__name__] = pair


def some(x):
    return len(x) > 0


def variance_spec(x: ax.Vector["n"]):
    return anp.sum(x**2) / len(x) - (anp.sum(x) / len(x)) ** 2


def variance(x):
    m = anp.mean(x)
    return anp.mean((x - m) ** 2)


claim(variance_spec, variance, some)


def rms_spec(x: ax.Vector["n"]):
    return anp.sqrt(anp.sum(x * x) / len(x))


def rms(x):
    return anp.sqrt(anp.mean(x**2))


claim(rms_spec, rms, some)


def positive_total(x, w):
    return anp.sum(w) > 0


def weighted_mean_spec(x: ax.Vector["n"], w: ax.Vector["n"]):
    return anp.sum(w * x) / anp.sum(w)


def weighted_mean(x, w):
    return (w / anp.sum(w)) @ x


claim(weighted_mean_spec, weighted_mean, positive_total)


def covariance_spec(x: ax.Vector["n"], y: ax.Vector["n"]):
    return anp.sum((x - anp.mean(x)) * (y - anp.mean(y))) / len(x)


def some_pairs(x, y):
    return len(x) > 0


def covariance(x, y):
    return (x @ y) / len(x) - anp.mean(x) * anp.mean(y)


claim(covariance_spec, covariance, some_pairs)


def squared_error_spec(x: ax.Vector["n"], y: ax.Vector["n"]):
    return anp.sum((x - y) ** 2) / len(x)


def squared_error(x, y):
    r = x - y
    return (r @ r) / len(x)


claim(squared_error_spec, squared_error, some_pairs)


def softmax_spec(x: ax.Vector["n"]):
    return anp.exp(x) / anp.sum(anp.exp(x))


def softmax(x):
    e = anp.exp(x - anp.max(x))
    return e / anp.sum(e)


claim(softmax_spec, softmax, some)


def relu_spec(x: ax.Vector["n"]):
    return anp.maximum(x, 0)


def relu(x):
    return anp.where(x > 0, x, 0)


claim(relu_spec, relu)


def sigmoid_loss_spec(x: ax.Vector["n"]):
    return -anp.sum(anp.log(1 / (1 + anp.exp(-x))))


def sigmoid_loss(x):
    return anp.sum(anp.log1p(anp.exp(-x)))


claim(sigmoid_loss_spec, sigmoid_loss)


def positive_scale(x, mu, s):
    return s > 0


def gaussian_spec(x: ax.Vector["n"], mu: ax.Real, s: ax.Real):
    return anp.sum(-(((x - mu) / s) ** 2) / 2 - anp.log(s))


def gaussian(x, mu, s):
    return -anp.sum((x - mu) ** 2) / (2 * s**2) - len(x) * anp.log(s)


claim(gaussian_spec, gaussian, positive_scale)


def chi_squared_guard(d, m, w):
    return anp.all(w > 0)


def chi_squared_spec(d: ax.Vector["n"], m: ax.Vector["n"], w: ax.Vector["n"]):
    return anp.sum((d - m) ** 2 / w)


def chi_squared(d, m, w):
    r = d - m
    return r @ (r / w)


claim(chi_squared_spec, chi_squared, chi_squared_guard)


def residual_spec(A: ax.Matrix["m", "n"], x: ax.Vector["n"], b: ax.Vector["m"]):
    return anp.sum((A @ x - b) ** 2)


def residual(A, x, b):
    r = b - A @ x
    return r @ r


claim(residual_spec, residual)


def gradient_spec(A: ax.Matrix["m", "n"], x: ax.Vector["n"], b: ax.Vector["m"]):
    return A.T @ A @ x - A.T @ b


def gradient(A, x, b):
    return A.T @ (A @ x - b)


claim(gradient_spec, gradient)


def quadratic_spec(A: ax.Matrix["n", "n"], x: ax.Vector["n"]):
    return x @ (A @ x)


def quadratic(A, x):
    return anp.sum(x * (A @ x))


claim(quadratic_spec, quadratic)


def column_sums_spec(A: ax.Matrix["m", "n"]):
    return anp.sum(2 * A, axis=0)


def column_sums(A):
    return 2 * anp.sum(A, axis=0)


claim(column_sums_spec, column_sums)


def scaled_running_sum_spec(x: ax.Vector["n"], c: ax.Real):
    return anp.cumsum(c * x)


def scaled_running_sum(x, c):
    return c * anp.cumsum(x)


claim(scaled_running_sum_spec, scaled_running_sum)


def distance_spec(a: ax.Real, b: ax.Real):
    return anp.abs(a - b)


def distance(a, b):
    return anp.maximum(a, b) - anp.minimum(a, b)


claim(distance_spec, distance)


def inverse_square_guard(r, k):
    return r > 0


def inverse_square_spec(r: ax.Real, k: ax.Real):
    return k / r**2


def inverse_square(r, k):
    return k * (1 / r) * (1 / r)


claim(inverse_square_spec, inverse_square, inverse_square_guard)


def tenth_spec(x: ax.Vector["n"]):
    return anp.sum(0.1 * x)


def tenth(x):
    return 0.1 * anp.sum(x)


# Its constant is rounded in float32 and exact in float64.
claim(tenth_spec, tenth)


def first_twice_spec(x: ax.Vector["n"], c: ax.Vector["m"]):
    return x[0] * 2


def first_twice(x, c):
    return x[0] + x[0]


def both(x, c):
    return len(x) > 0


claim(first_twice_spec, first_twice, both)


def loop_sum_spec(x: ax.Vector["n"]):
    return anp.sum(x)


def loop_sum(x):
    return lax.fori_loop(0, len(x), lambda i, s: s + x[i], 0.0)


claim(loop_sum_spec, loop_sum, into=OUTSIDE)


def rows_spec(A: ax.Matrix["m", "n"]):
    return ax.vmap(lambda r: anp.sum(r))(A)


def rows(A):
    return ax.vmap(lambda r: anp.sum(r))(A)


claim(rows_spec, rows)


def branch_spec(x: ax.Real):
    return nn.relu(x)


def branch(x):
    return lax.cond(x > 0, lambda: x, lambda: 0 * x)


claim(branch_spec, branch, into=OUTSIDE)
