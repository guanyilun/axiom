"""Every composite reduction behaves the same in every layer.

REDUCTIONS is the reference for each composite in ``axiom.numpy``: exact
values on small vectors, whether the empty vector is outside its domain, and
Lean claims over vectors of every length n with expected outcomes. The checks
below are generic, so a new composite needs only its entry here.
"""

import linecache
import os
import unittest
from fractions import Fraction
from importlib.util import find_spec

import sympy as sp

import axiom as ax
import axiom.numpy as anp
from axiom import lax, nn, ops
from axiom.backends.exact import DomainError
from axiom.backends.exact import evaluate as exact_evaluate
from axiom.core import REAL, Var, Vector
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture
from axiom.scipy import special, stats

F = Fraction
# Names call texts may use.
SCOPE = {
    "ax": ax,
    "anp": anp,
    "lax": lax,
    "nn": nn,
    "special": special,
    "stats": stats,
}

# name -> the call as source text over a vector x and reals c, d, e, points
# (x, scalars, exact value), whether the empty vector is undefined, points
# outside the domain (x, scalars), and claims. "scalars" is how many of c, d, e
# the entry uses (default 1); the scalars of a point are c or a tuple (c, d,
# ...). A claim is (reference body, implementation body, guard or None,
# expected status set). The reference is read from source, the implementation
# and the guard are traced, and Lean checks them for every vector length n.
REDUCTIONS = {
    "mean": {
        "call": "anp.mean(x)",
        "points": [
            ((F(1), F(2), F(6)), F(0), F(3)),
            ((F(1, 2), F(1, 3)), F(0), F(5, 12)),
            ((F(-4),), F(0), F(-4)),
        ],
        "empty_undefined": True,
        "claims": [
            ("anp.mean(x) + c", "anp.sum(x + c) / anp.size(x)", "nonempty", {"PROVED"}),
            ("c * anp.mean(x)", "anp.mean(c * x)", "nonempty", {"PROVED"}),
            (
                "anp.mean(x) / c",
                "anp.sum(x) / (anp.size(x) * c)",
                "nonempty_positive",
                {"PROVED"},
            ),
            # c may be zero.
            (
                "anp.mean(x) / c",
                "anp.sum(x) / (anp.size(x) * c)",
                "nonempty",
                {"UNKNOWN"},
            ),
            ("anp.mean(x)", "anp.sum(x) / (anp.size(x) + 1)", "nonempty", {"UNKNOWN"}),
            # Proves only if the empty vector were allowed.
            ("anp.mean(x) + c", "anp.sum(x + c) / anp.size(x)", None, {"UNKNOWN"}),
        ],
    },
    "sigmoid": {
        "call": "anp.sigmoid(c)",
        "points": [
            ((), F(0), F(1, 2)),
            ((), F(1), 1 / (1 + sp.exp(-1))),
            ((), F(-2), 1 / (1 + sp.exp(2))),
        ],
        "empty_undefined": False,
        "claims": [
            ("1", "anp.sigmoid(c) + anp.sigmoid(0 - c)", None, {"PROVED"}),
            ("anp.sigmoid(c)", "1 / (1 + anp.exp(0 - c))", None, {"PROVED"}),
            ("anp.sigmoid(c)", "anp.exp(c) / (1 + anp.exp(c))", None, {"PROVED"}),
            ("anp.sigmoid(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    "softplus": {
        "call": "anp.softplus(c)",
        "points": [
            ((), F(0), sp.log(2)),
            ((), F(1), sp.log(1 + sp.E)),
            ((), F(-1), sp.log(1 + sp.exp(-1))),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.softplus(c)", "anp.log(1 + anp.exp(c))", None, {"PROVED"}),
            ("anp.softplus(c)", "anp.log(anp.exp(c) + 1)", None, {"PROVED"}),
            ("anp.softplus(c)", "anp.exp(c)", None, {"UNKNOWN"}),
        ],
    },
    "log1p": {
        "call": "anp.log1p(c)",
        "points": [
            ((), F(0), F(0)),
            ((), F(1), sp.log(2)),
            ((), F(-1, 2), -sp.log(2)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.log1p(c)", "anp.log(1 + c)", "above_minus_one", {"PROVED"}),
            ("anp.log1p(c)", "c", "above_minus_one", {"UNKNOWN"}),
            # Proves only if log's domain were dropped.
            ("anp.log1p(c)", "anp.log1p(c) + 0", None, {"UNKNOWN"}),
        ],
    },
    "expm1": {
        "call": "anp.expm1(c)",
        "points": [
            ((), F(0), F(0)),
            ((), F(1), sp.E - 1),
            ((), F(-1), sp.exp(-1) - 1),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.exp(c)", "anp.expm1(c) + 1", None, {"PROVED"}),
            ("anp.expm1(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    "square": {
        "call": "anp.square(c)",
        "points": [((), F(3), F(9)), ((), F(-1, 2), F(1, 4))],
        "empty_undefined": False,
        "claims": [
            ("c * c", "anp.square(c)", None, {"PROVED"}),
            ("anp.square(c)", "anp.square(0 - c)", None, {"PROVED"}),
            ("anp.square(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    # Of real numbers here; tests/test_complex.py has complex ones.
    "conj": {
        "call": "c * anp.sum(anp.conj(x))",
        "points": [((F(1), F(-2), F(6)), F(3), F(15)), ((), F(3), F(0))],
        "empty_undefined": False,
        "claims": [
            ("x + c", "anp.conj(x) + c", None, {"PROVED"}),
            ("c - x", "c + anp.conj(x)", None, {"UNKNOWN"}),
        ],
    },
    "real": {
        "call": "c * anp.sum(anp.real(x))",
        "points": [((F(1), F(-2), F(6)), F(3), F(15)), ((), F(3), F(0))],
        "empty_undefined": False,
        "claims": [
            ("x + c", "anp.real(x + 1j * c) + c", None, {"PROVED"}),
            ("x", "anp.real(1j * x)", None, {"UNKNOWN"}),
        ],
    },
    "imag": {
        "call": "c + anp.sum(anp.imag(x))",
        "points": [((F(1), F(-2), F(6)), F(3), F(3)), ((), F(3), F(3))],
        "empty_undefined": False,
        "claims": [
            ("c * x", "anp.imag(c + 1j * c * x)", None, {"PROVED"}),
            ("x", "anp.imag(x)", None, {"UNKNOWN"}),
        ],
    },
    "vdot": {
        "call": "c * anp.vdot(x, x)",
        "points": [((F(1), F(2), F(6)), F(2), F(82)), ((), F(1), F(0))],
        "empty_undefined": False,
        "claims": [
            ("anp.sum(x * x)", "anp.vdot(x, x)", None, {"PROVED"}),
            (
                "c * anp.dot(x, x)",
                "anp.vdot(1j * x, 1j * c * x).real",
                None,
                {"PROVED"},
            ),
            ("anp.dot(x, x)", "anp.vdot(x, 1j * x).imag * c", None, {"UNKNOWN"}),
        ],
    },
    "fft": {
        "call": "anp.sum(anp.real(anp.fft.fft(x)))",
        "points": [((F(1), F(2)), F(0), 2), ((F(3),), F(0), 3), ((), F(0), 0)],
        "empty_undefined": False,
        "claims": [
            ("x", "anp.fft.ifft(anp.fft.fft(x)).real", None, {"PROVED"}),
            ("x", "anp.fft.fft(x).real", None, {"UNKNOWN"}),
        ],
    },
    "ifft": {
        "call": "c * anp.sum(anp.real(anp.fft.ifft(x)))",
        "points": [((F(1), F(2)), F(3), 3), ((F(3),), F(1), 3), ((), F(1), 0)],
        "empty_undefined": False,
        "claims": [
            ("c * x", "anp.fft.fft(c * anp.fft.ifft(x)).real", None, {"PROVED"}),
            ("x", "anp.fft.ifft(x).real", None, {"UNKNOWN"}),
        ],
    },
    "rfft": {
        "call": "anp.sum(anp.real(anp.fft.rfft(x)))",
        "points": [((F(1), F(2)), F(0), 2), ((F(3),), F(0), 3), ((), F(0), 0)],
        "empty_undefined": False,
        "claims": [
            ("x", "anp.fft.irfft(anp.fft.rfft(x), anp.size(x))", None, {"PROVED"}),
            ("x", "2 * anp.fft.irfft(anp.fft.rfft(x), anp.size(x))", None, {"UNKNOWN"}),
        ],
    },
    "irfft": {
        "call": "c * anp.sum(anp.fft.irfft(anp.fft.rfft(x), anp.size(x)))",
        "points": [((F(1), F(2)), F(3), 9), ((F(3),), F(1), 3), ((), F(1), 0)],
        "empty_undefined": False,
        "claims": [
            (
                "c * x",
                "anp.fft.irfft(c * anp.fft.rfft(x), anp.size(x))",
                None,
                {"PROVED"},
            ),
            (
                "x",
                "anp.fft.irfft(c * anp.fft.rfft(x), anp.size(x))",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    "eye": {
        "call": "c * anp.sum(anp.eye(anp.size(x)) @ x)",
        "points": [((F(1), F(2)), F(3), 9), ((F(3),), F(1), 3), ((), F(1), 0)],
        "empty_undefined": False,
        "claims": [
            ("x", "anp.eye(anp.size(x)) @ x", None, {"PROVED"}),
            ("c * x", "anp.eye(anp.size(x)) @ x", None, {"UNKNOWN"}),
        ],
    },
    "norm": {
        "call": "anp.norm(x)",
        "points": [
            ((F(3), F(4)), F(0), F(5)),
            ((F(1), F(1)), F(0), sp.sqrt(2)),
            ((), F(0), F(0)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.dot(x, x)", "anp.norm(x) * anp.norm(x)", None, {"PROVED"}),
            ("anp.norm(x)", "anp.sqrt(anp.sum(x * x))", None, {"PROVED"}),
            ("anp.norm(x)", "anp.sum(x)", None, {"UNKNOWN"}),
        ],
    },
    "full_like": {
        "call": "anp.dot(x, anp.full_like(x, c))",
        "points": [((F(1), F(-2), F(6)), F(3), F(15)), ((), F(3), F(0))],
        "empty_undefined": False,
        "claims": [
            ("c * anp.size(x)", "anp.sum(anp.full_like(x, c))", None, {"PROVED"}),
            ("x + c", "x + anp.full_like(x, c)", None, {"PROVED"}),
            ("c * x", "anp.full_like(x, c)", None, {"UNKNOWN"}),
        ],
    },
    "zeros_like": {
        "call": "anp.sum(x + anp.zeros_like(x))",
        "points": [((F(1), F(-2)), F(0), F(-1)), ((), F(0), F(0))],
        "empty_undefined": False,
        "claims": [
            ("x", "x + anp.zeros_like(x)", None, {"PROVED"}),
            ("x", "anp.zeros_like(x)", None, {"UNKNOWN"}),
        ],
    },
    "ones_like": {
        "call": "anp.dot(x, anp.ones_like(x))",
        "points": [((F(1), F(-2)), F(0), F(-1)), ((), F(0), F(0))],
        "empty_undefined": False,
        "claims": [
            ("anp.sum(x)", "x @ anp.ones_like(x)", None, {"PROVED"}),
            ("anp.size(x)", "x @ anp.ones_like(x)", None, {"UNKNOWN"}),
        ],
    },
    "ptp": {
        "call": "anp.ptp(x)",
        "points": [((F(1), F(-2), F(6)), F(0), F(8)), ((F(3),), F(0), F(0))],
        "empty_undefined": True,
        "claims": [
            ("anp.max(x) - anp.min(x)", "anp.ptp(x)", "nonempty", {"PROVED"}),
            ("anp.ptp(x)", "anp.max(x)", "nonempty", {"UNKNOWN"}),
        ],
    },
    "count_nonzero": {
        "call": "anp.count_nonzero(x)",
        "points": [((F(1), F(0), F(-6)), F(0), F(2)), ((), F(0), F(0))],
        "empty_undefined": False,
        "claims": [
            (
                "anp.sum(anp.where(x == 0, 0, 1))",
                "anp.count_nonzero(x)",
                None,
                {"PROVED"},
            ),
            ("anp.count_nonzero(x)", "anp.size(x)", None, {"UNKNOWN"}),
        ],
    },
    "isclose": {
        "call": "anp.where(anp.isclose(c, d), 1, 0)",
        "scalars": 2,
        "points": [
            ((), (F(1), F(1)), F(1)),
            ((), (F(1), F(2)), F(0)),
            ((), (F(1000), F(1000) + F(1, 200)), F(1)),
            ((), (F(1), F(1) + F(1, 200)), F(0)),
        ],
        "empty_undefined": False,
        "claims": [
            ("1", "anp.where(anp.isclose(c, c), 1, 0)", None, {"PROVED"}),
            # The tolerance is relative to the second number.
            (
                "anp.where(anp.isclose(c, d), 1, 0)",
                "anp.where(anp.isclose(d, c), 1, 0)",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    "allclose": {
        "call": "anp.where(anp.allclose(x, c), 1, 0)",
        "points": [
            ((F(1), F(1)), F(1), F(1)),
            ((F(1), F(2)), F(1), F(0)),
            ((), F(1), F(1)),
        ],
        "empty_undefined": False,
        "claims": [
            ("1", "anp.where(anp.allclose(x, x), 1, 0)", None, {"PROVED"}),
            ("1", "anp.where(anp.allclose(x, c), 1, 0)", None, {"UNKNOWN"}),
        ],
    },
    "nn.softmax": {
        "call": "anp.dot(x, nn.softmax(x))",
        "points": [
            ((F(2), F(2)), F(0), F(2)),
            ((F(0), F(1)), F(0), sp.E / (1 + sp.E)),
        ],
        "empty_undefined": True,
        "claims": [
            ("1", "anp.sum(nn.softmax(x))", "nonempty", {"PROVED"}),
            ("1", "anp.sum(nn.softmax(x))", None, {"UNKNOWN"}),
        ],
    },
    "nn.log_softmax": {
        "call": "anp.sum(nn.log_softmax(x))",
        "points": [
            ((F(2), F(2)), F(0), -2 * sp.log(2)),
            ((F(3),), F(0), F(0)),
        ],
        "empty_undefined": True,
        "claims": [
            (
                "anp.sum(x - special.logsumexp(x))",
                "anp.sum(nn.log_softmax(x))",
                "nonempty",
                {"PROVED"},
            ),
            ("0", "anp.sum(nn.log_softmax(x))", "nonempty", {"UNKNOWN"}),
        ],
    },
    "nn.standardize": {
        "call": "anp.dot(x, nn.standardize(x))",
        "points": [
            ((F(2), F(2)), F(0), F(0)),
            ((F(1), F(3)), F(0), 2 / sp.sqrt(1 + F(1e-05))),
        ],
        "empty_undefined": True,
        "claims": [
            (
                "anp.sum((x - anp.mean(x)) / anp.sqrt(anp.var(x) + 0.00001))",
                "anp.sum(nn.standardize(x))",
                "nonempty",
                {"PROVED"},
            ),
            ("1", "anp.sum(nn.standardize(x))", "nonempty", {"UNKNOWN"}),
        ],
    },
    "scipy.special.logsumexp": {
        "call": "special.logsumexp(x)",
        "points": [
            ((F(0),), F(0), F(0)),
            ((F(0), F(0)), F(0), sp.log(2)),
            ((F(1), F(2)), F(0), sp.log(sp.E + sp.E**2)),
        ],
        "empty_undefined": True,
        "claims": [
            (
                "special.logsumexp(x)",
                "anp.log(anp.sum(anp.exp(x)))",
                "nonempty",
                {"PROVED"},
            ),
            ("special.logsumexp(x)", "anp.sum(x)", "nonempty", {"UNKNOWN"}),
            # The sum is 0 for the empty vector, where log is undefined.
            ("special.logsumexp(x)", "special.logsumexp(x) + 0", None, {"UNKNOWN"}),
        ],
    },
    "exp2": {
        "call": "anp.exp2(c)",
        "points": [
            ((), F(0), F(1)),
            ((), F(3), F(8)),
            ((), F(-1), F(1, 2)),
            ((), F(1, 2), sp.sqrt(2)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.exp2(c)", "anp.exp(c * anp.log(2))", None, {"PROVED"}),
            ("anp.log(anp.exp2(c))", "c * anp.log(2)", None, {"PROVED"}),
            ("anp.exp2(c) * anp.exp2(c)", "anp.exp2(2 * c)", None, {"PROVED"}),
            ("anp.exp2(c)", "2 * c", None, {"UNKNOWN"}),
        ],
    },
    "logaddexp": {
        "call": "anp.logaddexp(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(0), F(0)), sp.log(2)),
            ((), (F(1), F(2)), sp.log(sp.E + sp.E**2)),
            ((), (F(-1), F(3)), sp.log(sp.exp(-1) + sp.exp(3))),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.logaddexp(c, d)", "anp.logaddexp(d, c)", None, {"PROVED"}),
            (
                "anp.exp(anp.logaddexp(c, d))",
                "anp.exp(c) + anp.exp(d)",
                None,
                {"PROVED"},
            ),
            ("anp.logaddexp(c, c)", "c + anp.log(2)", None, {"PROVED"}),
            ("anp.logaddexp(c, d)", "anp.maximum(c, d)", None, {"UNKNOWN"}),
        ],
    },
    "logaddexp2": {
        "call": "anp.logaddexp2(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(0), F(0)), F(1)),
            ((), (F(3), F(3)), F(4)),
            ((), (F(1), F(2)), sp.log(6) / sp.log(2)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.logaddexp2(c, d)", "anp.logaddexp2(d, c)", None, {"PROVED"}),
            ("anp.logaddexp2(c, c)", "c + 1", None, {"PROVED"}),
            (
                "anp.exp2(anp.logaddexp2(c, d))",
                "anp.exp2(c) + anp.exp2(d)",
                None,
                {"PROVED"},
            ),
            ("anp.logaddexp2(c, d)", "anp.maximum(c, d)", None, {"UNKNOWN"}),
        ],
    },
    "hypot": {
        "call": "anp.hypot(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(3), F(4)), F(5)),
            ((), (F(1), F(1)), sp.sqrt(2)),
            ((), (F(0), F(-2)), F(2)),
            ((), (F(5, 2), F(6)), F(13, 2)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.hypot(c, d) * anp.hypot(c, d)", "c * c + d * d", None, {"PROVED"}),
            ("anp.hypot(c, d)", "anp.hypot(d, c)", None, {"PROVED"}),
            ("anp.abs(c)", "anp.hypot(c, 0)", None, {"PROVED"}),
            ("anp.hypot(c, d)", "c + d", None, {"UNKNOWN"}),
        ],
    },
    "reciprocal": {
        "call": "anp.reciprocal(c)",
        "points": [((), F(2), F(1, 2)), ((), F(-1, 3), F(-3))],
        "empty_undefined": False,
        "outside": [((), F(0))],
        "claims": [
            ("1", "anp.reciprocal(c) * c", "c_nonzero", {"PROVED"}),
            ("c", "anp.reciprocal(anp.reciprocal(c))", "c_nonzero", {"PROVED"}),
            ("anp.reciprocal(c)", "anp.reciprocal(c) + 0", None, {"UNKNOWN"}),
        ],
    },
    "negative": {
        "call": "anp.negative(c)",
        "points": [((), F(2), F(-2)), ((), F(-1, 3), F(1, 3))],
        "empty_undefined": False,
        "claims": [
            ("0 - c", "anp.negative(c)", None, {"PROVED"}),
            ("c", "anp.negative(anp.negative(c))", None, {"PROVED"}),
            ("0 - anp.sum(x)", "anp.sum(anp.negative(x))", None, {"PROVED"}),
            ("anp.negative(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    "positive": {
        "call": "anp.positive(c)",
        "points": [((), F(2), F(2)), ((), F(-1, 3), F(-1, 3))],
        "empty_undefined": False,
        "claims": [
            ("c", "anp.positive(c)", None, {"PROVED"}),
            ("anp.sum(x)", "anp.sum(anp.positive(x))", None, {"PROVED"}),
            ("anp.positive(c)", "0 - c", None, {"UNKNOWN"}),
        ],
    },
    "heaviside": {
        "call": "anp.heaviside(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(-1), F(1, 2)), F(0)),
            ((), (F(0), F(1, 2)), F(1, 2)),
            ((), (F(2), F(1, 2)), F(1)),
            ((), (F(0), F(1)), F(1)),
        ],
        "empty_undefined": False,
        "claims": [
            (
                "1",
                "anp.heaviside(c, d) + anp.heaviside(0 - c, d)",
                "c_nonzero",
                {"PROVED"},
            ),
            ("anp.heaviside(c, d)", "d", None, {"UNKNOWN"}),
        ],
    },
    # On reals -0 = 0, so the sign of a zero second argument is +.
    "fmax": {
        "call": "anp.fmax(c, d)",
        "scalars": 2,
        "points": [((), (F(1, 2), F(3, 2)), F(3, 2)), ((), (F(-1), F(-2)), F(-1))],
        "empty_undefined": False,
        "claims": [
            ("anp.maximum(c, d)", "anp.fmax(c, d)", None, {"PROVED"}),
            ("anp.fmax(c, d)", "c", None, {"UNKNOWN"}),
        ],
    },
    "fmin": {
        "call": "anp.fmin(c, d)",
        "scalars": 2,
        "points": [((), (F(1, 2), F(3, 2)), F(1, 2)), ((), (F(-1), F(-2)), F(-2))],
        "empty_undefined": False,
        "claims": [
            ("anp.minimum(c, d)", "anp.fmin(c, d)", None, {"PROVED"}),
            ("anp.fmin(c, d)", "c", None, {"UNKNOWN"}),
        ],
    },
    # As in NumPy, a lower bound above the upper bound gives the upper bound.
    "clip": {
        "call": "anp.clip(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(5), F(0), F(1)), F(1)),
            ((), (F(-1), F(0), F(1)), F(0)),
            ((), (F(1, 2), F(0), F(1)), F(1, 2)),
            ((), (F(1), F(2), F(0)), F(0)),
        ],
        "empty_undefined": False,
        "claims": [
            ("c", "anp.clip(c, d, e)", "between", {"PROVED"}),
            (
                "anp.maximum(d, anp.minimum(c, e))",
                "anp.clip(c, d, e)",
                "ordered",
                {"PROVED"},
            ),
            ("anp.clip(c, d, e)", "c", None, {"UNKNOWN"}),
        ],
    },
    "trunc": {
        "call": "anp.trunc(c)",
        "points": [
            ((), F(3, 2), F(1)),
            ((), F(-3, 2), F(-1)),
            ((), F(2), F(2)),
            ((), F(-1, 2), F(0)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.floor(c)", "anp.trunc(c)", "nonnegative", {"PROVED"}),
            ("anp.ceil(c)", "anp.trunc(c)", "negative", {"PROVED"}),
            ("anp.trunc(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    # Floored remainder, with the sign of the divisor.
    "mod": {
        "call": "anp.mod(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(7), F(3)), F(1)),
            ((), (F(-7), F(3)), F(2)),
            ((), (F(7), F(-3)), F(-2)),
            ((), (F(5, 2), F(1)), F(1, 2)),
        ],
        "empty_undefined": False,
        "outside": [((), (F(1), F(0)))],
        "claims": [
            ("anp.mod(c, d)", "anp.mod(c + d, d)", "d_nonzero", {"PROVED"}),
            ("anp.mod(c, d)", "c", "d_nonzero", {"UNKNOWN"}),
            ("anp.mod(c, d)", "anp.mod(c, d) + 0", None, {"UNKNOWN"}),
        ],
    },
    # Truncated remainder, with the sign of the dividend.
    "fmod": {
        "call": "anp.fmod(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(7), F(3)), F(1)),
            ((), (F(-7), F(3)), F(-1)),
            ((), (F(7), F(-3)), F(1)),
            ((), (F(5, 2), F(1)), F(1, 2)),
        ],
        "empty_undefined": False,
        "outside": [((), (F(1), F(0)))],
        "claims": [
            ("anp.fmod(c, d)", "c - anp.trunc(c / d) * d", "d_nonzero", {"PROVED"}),
            ("anp.fmod(c, d)", "anp.mod(c, d)", "d_nonzero", {"UNKNOWN"}),
            ("anp.fmod(c, d)", "anp.fmod(c, d) + 0", None, {"UNKNOWN"}),
        ],
    },
    "nn.relu": {
        "call": "nn.relu(c)",
        "points": [((), F(2), F(2)), ((), F(-1), F(0)), ((), F(0), F(0))],
        "empty_undefined": False,
        "claims": [
            ("anp.maximum(c, 0)", "nn.relu(c)", None, {"PROVED"}),
            ("c", "nn.relu(c) - nn.relu(0 - c)", None, {"PROVED"}),
            ("nn.relu(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    "nn.relu6": {
        "call": "nn.relu6(c)",
        "points": [((), F(7), F(6)), ((), F(3), F(3)), ((), F(-1), F(0))],
        "empty_undefined": False,
        "claims": [
            ("anp.minimum(nn.relu(c), 6)", "nn.relu6(c)", None, {"PROVED"}),
            ("nn.relu6(c)", "nn.relu(c)", None, {"UNKNOWN"}),
        ],
    },
    # alpha defaults to 1.
    "nn.elu": {
        "call": "nn.elu(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(2), F(1)), F(2)),
            ((), (F(-1), F(1)), sp.exp(-1) - 1),
            ((), (F(-1), F(1, 2)), (sp.exp(-1) - 1) / 2),
        ],
        "empty_undefined": False,
        "claims": [
            ("nn.elu(c, 1)", "nn.elu(c)", None, {"PROVED"}),
            ("c", "nn.elu(c, d)", "nonnegative", {"PROVED"}),
            ("nn.elu(c, d)", "c", None, {"UNKNOWN"}),
        ],
    },
    # alpha defaults to 1. At alpha = 0 JAX gives the limit 0, which the
    # entry leaves open.
    "nn.celu": {
        "call": "nn.celu(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(2), F(1)), F(2)),
            ((), (F(-1), F(1)), sp.exp(-1) - 1),
            ((), (F(-1), F(2)), 2 * (sp.exp(sp.Rational(-1, 2)) - 1)),
        ],
        "empty_undefined": False,
        "claims": [
            ("nn.celu(c, 1)", "nn.celu(c)", None, {"PROVED"}),
            ("nn.elu(c, 1)", "nn.celu(c, 1)", None, {"PROVED"}),
            ("nn.celu(c, d)", "c", "d_nonzero", {"UNKNOWN"}),
        ],
    },
    # negative_slope defaults to 0.01.
    "nn.leaky_relu": {
        "call": "nn.leaky_relu(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(2), F(1, 10)), F(2)),
            ((), (F(-2), F(1, 10)), F(-1, 5)),
            ((), (F(0), F(1, 10)), F(0)),
        ],
        "empty_undefined": False,
        "claims": [
            ("nn.leaky_relu(c, 0.01)", "nn.leaky_relu(c)", None, {"PROVED"}),
            ("nn.relu(c)", "nn.leaky_relu(c, 0)", None, {"PROVED"}),
            ("nn.leaky_relu(c, d)", "c", None, {"UNKNOWN"}),
        ],
    },
    "nn.silu": {
        "call": "nn.silu(c)",
        "points": [((), F(0), F(0)), ((), F(1), 1 / (1 + sp.exp(-1)))],
        "empty_undefined": False,
        "claims": [
            ("c * anp.sigmoid(c)", "nn.silu(c)", None, {"PROVED"}),
            ("c / (1 + anp.exp(0 - c))", "nn.silu(c)", None, {"PROVED"}),
            ("nn.silu(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    "nn.log_sigmoid": {
        "call": "nn.log_sigmoid(c)",
        "points": [((), F(0), -sp.log(2)), ((), F(1), -sp.log(1 + sp.exp(-1)))],
        "empty_undefined": False,
        "claims": [
            ("0 - anp.softplus(0 - c)", "nn.log_sigmoid(c)", None, {"PROVED"}),
            ("anp.log(anp.sigmoid(c))", "nn.log_sigmoid(c)", None, {"PROVED"}),
            ("nn.log_sigmoid(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    "nn.soft_sign": {
        "call": "nn.soft_sign(c)",
        "points": [((), F(1), F(1, 2)), ((), F(-3), F(-3, 4)), ((), F(0), F(0))],
        "empty_undefined": False,
        "claims": [
            ("0 - nn.soft_sign(c)", "nn.soft_sign(0 - c)", None, {"PROVED"}),
            # Proves only if the function is total.
            ("nn.soft_sign(c)", "nn.soft_sign(c) + 0", None, {"PROVED"}),
            ("nn.soft_sign(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    # b defaults to 4; b < 0 can make the square root undefined.
    "nn.squareplus": {
        "call": "nn.squareplus(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(0), F(4)), F(1)),
            ((), (F(3), F(16)), F(4)),
            ((), (F(-2), F(0)), F(0)),
        ],
        "empty_undefined": False,
        "outside": [((), (F(0), F(-1)))],
        "claims": [
            ("nn.squareplus(c, 4)", "nn.squareplus(c)", None, {"PROVED"}),
            (
                "(c + anp.sqrt(c * c + d)) / 2",
                "nn.squareplus(c, d)",
                "positive_d",
                {"PROVED"},
            ),
            ("nn.squareplus(c, d)", "c", "positive_d", {"UNKNOWN"}),
            ("nn.squareplus(c, d)", "nn.squareplus(c, d) + 0", None, {"UNKNOWN"}),
        ],
    },
    "nn.mish": {
        "call": "nn.mish(c)",
        "points": [((), F(0), F(0)), ((), F(1), sp.tanh(sp.log(1 + sp.E)))],
        "empty_undefined": False,
        "claims": [
            ("c * anp.tanh(anp.softplus(c))", "nn.mish(c)", None, {"PROVED"}),
            ("nn.mish(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    "nn.hard_tanh": {
        "call": "nn.hard_tanh(c)",
        "points": [((), F(2), F(1)), ((), F(-3), F(-1)), ((), F(1, 2), F(1, 2))],
        "empty_undefined": False,
        "claims": [
            ("c", "nn.hard_tanh(c)", "inside_unit", {"PROVED"}),
            ("0 - nn.hard_tanh(c)", "nn.hard_tanh(0 - c)", None, {"PROVED"}),
            ("nn.hard_tanh(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    "nn.hard_sigmoid": {
        "call": "nn.hard_sigmoid(c)",
        "points": [((), F(0), F(1, 2)), ((), F(3), F(1)), ((), F(-4), F(0))],
        "empty_undefined": False,
        "claims": [
            ("nn.relu6(c + 3) / 6", "nn.hard_sigmoid(c)", None, {"PROVED"}),
            ("1", "nn.hard_sigmoid(c) + nn.hard_sigmoid(0 - c)", None, {"PROVED"}),
            ("nn.hard_sigmoid(c)", "anp.sigmoid(c)", None, {"UNKNOWN"}),
        ],
    },
    "nn.hard_silu": {
        "call": "nn.hard_silu(c)",
        "points": [((), F(0), F(0)), ((), F(3), F(3)), ((), F(-1), F(-1, 3))],
        "empty_undefined": False,
        "claims": [
            ("c * nn.hard_sigmoid(c)", "nn.hard_silu(c)", None, {"PROVED"}),
            ("nn.hard_silu(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    "nn.log1mexp": {
        "call": "nn.log1mexp(c)",
        "points": [
            ((), F(1), sp.log(1 - sp.exp(-1))),
            ((), F(2), sp.log(1 - sp.exp(-2))),
        ],
        "empty_undefined": False,
        "outside": [((), F(0)), ((), F(-1))],
        "claims": [
            ("anp.log(1 - anp.exp(0 - c))", "nn.log1mexp(c)", "positive", {"PROVED"}),
            ("nn.log1mexp(c)", "c", "positive", {"UNKNOWN"}),
            ("nn.log1mexp(c)", "nn.log1mexp(c) + 0", None, {"UNKNOWN"}),
        ],
    },
    "nn.logmeanexp": {
        "call": "nn.logmeanexp(x)",
        "points": [
            ((F(0), F(0)), F(0), F(0)),
            ((F(1), F(2)), F(0), sp.log((sp.E + sp.E**2) / 2)),
        ],
        "empty_undefined": True,
        "claims": [
            (
                "special.logsumexp(x) - anp.log(anp.size(x))",
                "nn.logmeanexp(x)",
                "nonempty",
                {"PROVED"},
            ),
            ("nn.logmeanexp(x)", "special.logsumexp(x)", "nonempty", {"UNKNOWN"}),
        ],
    },
    # The tanh approximation, jax.nn.gelu's default (approximate=True).
    "nn.gelu": {
        "call": "nn.gelu(c)",
        "points": [
            ((), F(0), F(0)),
            (
                (),
                F(1),
                (1 + sp.tanh(sp.sqrt(2 / sp.pi) * (1 + sp.Rational(F(0.044715))))) / 2,
            ),
        ],
        "empty_undefined": False,
        "claims": [
            (
                (
                    "c / 2 * (1 + anp.tanh(anp.sqrt(2 / (4 * anp.arctan(1)))"
                    " * (c + 0.044715 * c * c * c)))"
                ),
                "nn.gelu(c)",
                None,
                {"PROVED"},
            ),
            ("nn.gelu(c)", "nn.relu(c)", None, {"UNKNOWN"}),
        ],
    },
    "nn.identity": {
        "call": "nn.identity(c)",
        "points": [((), F(2), F(2)), ((), F(-1, 3), F(-1, 3))],
        "empty_undefined": False,
        "claims": [
            ("c", "nn.identity(c)", None, {"PROVED"}),
            ("anp.sum(x)", "anp.sum(nn.identity(x))", None, {"PROVED"}),
            ("nn.identity(c)", "0 - c", None, {"UNKNOWN"}),
        ],
    },
    # Zero where x = 0 and y >= 0, as SciPy's kl_div.
    "scipy.special.kl_div": {
        "call": "special.kl_div(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(1), F(1)), F(0)),
            ((), (F(0), F(2)), F(2)),
            ((), (F(2), F(1)), 2 * sp.log(2) - 1),
        ],
        "empty_undefined": False,
        "outside": [((), (F(-1), F(1))), ((), (F(1), F(0)))],
        "claims": [
            ("0", "special.kl_div(c, c)", "positive", {"PROVED"}),
            (
                "special.rel_entr(c, d) - c + d",
                "special.kl_div(c, d)",
                "positive_cd",
                {"PROVED"},
            ),
            ("special.kl_div(c, d)", "c", None, {"UNKNOWN"}),
        ],
    },
    "scipy.special.boxcox1p": {
        "call": "special.boxcox1p(c, d)",
        "scalars": 2,
        "points": [
            ((), (F(1), F(0)), sp.log(2)),
            ((), (F(3), F(1, 2)), F(2)),
            ((), (F(0), F(2)), F(0)),
        ],
        "empty_undefined": False,
        "outside": [((), (F(-2), F(1)))],
        "claims": [
            (
                "special.boxcox(1 + c, d)",
                "special.boxcox1p(c, d)",
                "above_minus_one",
                {"PROVED"},
            ),
            ("special.boxcox1p(c, d)", "c", "above_minus_one", {"UNKNOWN"}),
        ],
    },
    "scipy.special.cosm1": {
        "call": "special.cosm1(c)",
        "points": [((), F(0), F(0)), ((), F(1), sp.cos(1) - 1)],
        "empty_undefined": False,
        "claims": [
            ("anp.cos(c) - 1", "special.cosm1(c)", None, {"PROVED"}),
            ("special.cosm1(c)", "special.cosm1(0 - c)", None, {"PROVED"}),
            ("special.cosm1(c)", "c", None, {"UNKNOWN"}),
        ],
    },
    # Densities with loc and scale (defaults 0 and 1), defined for scale > 0.
    "scipy.stats.norm.logpdf": {
        "call": "stats.norm.logpdf(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(0), F(0), F(1)), -sp.log(2 * sp.pi) / 2),
            ((), (F(1), F(0), F(1)), -sp.Rational(1, 2) - sp.log(2 * sp.pi) / 2),
            (
                (),
                (F(3), F(1), F(2)),
                -sp.Rational(1, 2) - sp.log(2) - sp.log(2 * sp.pi) / 2,
            ),
        ],
        "empty_undefined": False,
        "outside": [((), (F(0), F(0), F(0))), ((), (F(0), F(0), F(-1)))],
        "claims": [
            ("stats.norm.logpdf(c, 0, 1)", "stats.norm.logpdf(c)", None, {"PROVED"}),
            (
                (
                    "0 - anp.size(x) * (anp.log(e) + anp.log(8 * anp.arctan(1)) / 2)"
                    " - anp.sum((x - d) * (x - d)) / (2 * e * e)"
                ),
                "anp.sum(stats.norm.logpdf(x, d, e))",
                "positive_e",
                {"PROVED"},
            ),
            ("stats.norm.logpdf(c, d, e)", "c", "positive_e", {"UNKNOWN"}),
            (
                "stats.norm.logpdf(c, d, e)",
                "stats.norm.logpdf(c, d, e) + 0",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    "scipy.stats.norm.pdf": {
        "call": "stats.norm.pdf(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(0), F(0), F(1)), sp.exp(-sp.log(2 * sp.pi) / 2)),
            (
                (),
                (F(1), F(0), F(1)),
                sp.exp(-sp.Rational(1, 2) - sp.log(2 * sp.pi) / 2),
            ),
            (
                (),
                (F(3), F(1), F(2)),
                sp.exp(-sp.Rational(1, 2) - sp.log(2) - sp.log(2 * sp.pi) / 2),
            ),
        ],
        "empty_undefined": False,
        "outside": [((), (F(0), F(0), F(0))), ((), (F(0), F(0), F(-1)))],
        "claims": [
            ("stats.norm.pdf(c, 0, 1)", "stats.norm.pdf(c)", None, {"PROVED"}),
            (
                "anp.exp(stats.norm.logpdf(c, d, e))",
                "stats.norm.pdf(c, d, e)",
                "positive_e",
                {"PROVED"},
            ),
            ("stats.norm.pdf(c, d, e)", "c", "positive_e", {"UNKNOWN"}),
            (
                "stats.norm.pdf(c, d, e)",
                "stats.norm.pdf(c, d, e) + 0",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    "scipy.stats.laplace.logpdf": {
        "call": "stats.laplace.logpdf(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(0), F(0), F(1)), -sp.log(2)),
            ((), (F(3), F(1), F(2)), -sp.log(4) - 1),
            ((), (F(-1), F(0), F(1)), -sp.log(2) - 1),
        ],
        "empty_undefined": False,
        "outside": [((), (F(0), F(0), F(0))), ((), (F(0), F(0), F(-1)))],
        "claims": [
            (
                "stats.laplace.logpdf(c, 0, 1)",
                "stats.laplace.logpdf(c)",
                None,
                {"PROVED"},
            ),
            (
                "0 - anp.size(x) * anp.log(2 * e) - anp.sum(anp.abs(x - d)) / e",
                "anp.sum(stats.laplace.logpdf(x, d, e))",
                "positive_e",
                {"PROVED"},
            ),
            ("stats.laplace.logpdf(c, d, e)", "c", "positive_e", {"UNKNOWN"}),
            (
                "stats.laplace.logpdf(c, d, e)",
                "stats.laplace.logpdf(c, d, e) + 0",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    "scipy.stats.laplace.pdf": {
        "call": "stats.laplace.pdf(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(0), F(0), F(1)), sp.exp(-sp.log(2))),
            ((), (F(3), F(1), F(2)), sp.exp(-sp.log(4) - 1)),
            ((), (F(-1), F(0), F(1)), sp.exp(-sp.log(2) - 1)),
        ],
        "empty_undefined": False,
        "outside": [((), (F(0), F(0), F(0))), ((), (F(0), F(0), F(-1)))],
        "claims": [
            ("stats.laplace.pdf(c, 0, 1)", "stats.laplace.pdf(c)", None, {"PROVED"}),
            (
                "anp.exp(stats.laplace.logpdf(c, d, e))",
                "stats.laplace.pdf(c, d, e)",
                "positive_e",
                {"PROVED"},
            ),
            ("stats.laplace.pdf(c, d, e)", "c", "positive_e", {"UNKNOWN"}),
            (
                "stats.laplace.pdf(c, d, e)",
                "stats.laplace.pdf(c, d, e) + 0",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    "scipy.stats.logistic.logpdf": {
        "call": "stats.logistic.logpdf(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(0), F(0), F(1)), -2 * sp.log(2)),
            ((), (F(1), F(0), F(1)), -1 - 2 * sp.log(1 + sp.exp(-1))),
            ((), (F(3), F(1), F(2)), -1 - 2 * sp.log(1 + sp.exp(-1)) - sp.log(2)),
        ],
        "empty_undefined": False,
        "outside": [((), (F(0), F(0), F(0))), ((), (F(0), F(0), F(-1)))],
        "claims": [
            (
                "stats.logistic.logpdf(c, 0, 1)",
                "stats.logistic.logpdf(c)",
                None,
                {"PROVED"},
            ),
            ("stats.logistic.logpdf(c, d, e)", "c", "positive_e", {"UNKNOWN"}),
            (
                "stats.logistic.logpdf(c, d, e)",
                "stats.logistic.logpdf(c, d, e) + 0",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    "scipy.stats.logistic.pdf": {
        "call": "stats.logistic.pdf(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(0), F(0), F(1)), sp.exp(-2 * sp.log(2))),
            ((), (F(1), F(0), F(1)), sp.exp(-1 - 2 * sp.log(1 + sp.exp(-1)))),
            (
                (),
                (F(3), F(1), F(2)),
                sp.exp(-1 - 2 * sp.log(1 + sp.exp(-1)) - sp.log(2)),
            ),
        ],
        "empty_undefined": False,
        "outside": [((), (F(0), F(0), F(0))), ((), (F(0), F(0), F(-1)))],
        "claims": [
            ("stats.logistic.pdf(c, 0, 1)", "stats.logistic.pdf(c)", None, {"PROVED"}),
            (
                "anp.exp(stats.logistic.logpdf(c, d, e))",
                "stats.logistic.pdf(c, d, e)",
                "positive_e",
                {"PROVED"},
            ),
            ("stats.logistic.pdf(c, d, e)", "c", "positive_e", {"UNKNOWN"}),
            (
                "stats.logistic.pdf(c, d, e)",
                "stats.logistic.pdf(c, d, e) + 0",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    "scipy.stats.cauchy.logpdf": {
        "call": "stats.cauchy.logpdf(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(0), F(0), F(1)), -sp.log(sp.pi)),
            ((), (F(1), F(0), F(1)), -sp.log(2 * sp.pi)),
            ((), (F(3), F(1), F(2)), -sp.log(4 * sp.pi)),
        ],
        "empty_undefined": False,
        "outside": [((), (F(0), F(0), F(0))), ((), (F(0), F(0), F(-1)))],
        "claims": [
            (
                "stats.cauchy.logpdf(c, 0, 1)",
                "stats.cauchy.logpdf(c)",
                None,
                {"PROVED"},
            ),
            ("stats.cauchy.logpdf(c, d, e)", "c", "positive_e", {"UNKNOWN"}),
            (
                "stats.cauchy.logpdf(c, d, e)",
                "stats.cauchy.logpdf(c, d, e) + 0",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    "scipy.stats.cauchy.pdf": {
        "call": "stats.cauchy.pdf(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(0), F(0), F(1)), sp.exp(-sp.log(sp.pi))),
            ((), (F(1), F(0), F(1)), sp.exp(-sp.log(2 * sp.pi))),
            ((), (F(3), F(1), F(2)), sp.exp(-sp.log(4 * sp.pi))),
        ],
        "empty_undefined": False,
        "outside": [((), (F(0), F(0), F(0))), ((), (F(0), F(0), F(-1)))],
        "claims": [
            ("stats.cauchy.pdf(c, 0, 1)", "stats.cauchy.pdf(c)", None, {"PROVED"}),
            (
                "anp.exp(stats.cauchy.logpdf(c, d, e))",
                "stats.cauchy.pdf(c, d, e)",
                "positive_e",
                {"PROVED"},
            ),
            ("stats.cauchy.pdf(c, d, e)", "c", "positive_e", {"UNKNOWN"}),
            (
                "stats.cauchy.pdf(c, d, e)",
                "stats.cauchy.pdf(c, d, e) + 0",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    "scipy.stats.gumbel_r.logpdf": {
        "call": "stats.gumbel_r.logpdf(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(0), F(0), F(1)), -1),
            ((), (F(1), F(0), F(1)), -1 - sp.exp(-1)),
            ((), (F(3), F(1), F(2)), -1 - sp.exp(-1) - sp.log(2)),
        ],
        "empty_undefined": False,
        "outside": [((), (F(0), F(0), F(0))), ((), (F(0), F(0), F(-1)))],
        "claims": [
            (
                "stats.gumbel_r.logpdf(c, 0, 1)",
                "stats.gumbel_r.logpdf(c)",
                None,
                {"PROVED"},
            ),
            (
                (
                    "0 - anp.sum(x - d) / e - anp.sum(anp.exp((d - x) / e))"
                    " - anp.size(x) * anp.log(e)"
                ),
                "anp.sum(stats.gumbel_r.logpdf(x, d, e))",
                "positive_e",
                {"PROVED"},
            ),
            ("stats.gumbel_r.logpdf(c, d, e)", "c", "positive_e", {"UNKNOWN"}),
            (
                "stats.gumbel_r.logpdf(c, d, e)",
                "stats.gumbel_r.logpdf(c, d, e) + 0",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    "scipy.stats.gumbel_r.pdf": {
        "call": "stats.gumbel_r.pdf(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(0), F(0), F(1)), sp.exp(-1)),
            ((), (F(1), F(0), F(1)), sp.exp(-1 - sp.exp(-1))),
            ((), (F(3), F(1), F(2)), sp.exp(-1 - sp.exp(-1) - sp.log(2))),
        ],
        "empty_undefined": False,
        "outside": [((), (F(0), F(0), F(0))), ((), (F(0), F(0), F(-1)))],
        "claims": [
            ("stats.gumbel_r.pdf(c, 0, 1)", "stats.gumbel_r.pdf(c)", None, {"PROVED"}),
            (
                "anp.exp(stats.gumbel_r.logpdf(c, d, e))",
                "stats.gumbel_r.pdf(c, d, e)",
                "positive_e",
                {"PROVED"},
            ),
            ("stats.gumbel_r.pdf(c, d, e)", "c", "positive_e", {"UNKNOWN"}),
            (
                "stats.gumbel_r.pdf(c, d, e)",
                "stats.gumbel_r.pdf(c, d, e) + 0",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    "scipy.stats.gumbel_l.logpdf": {
        "call": "stats.gumbel_l.logpdf(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(0), F(0), F(1)), -1),
            ((), (F(1), F(0), F(1)), 1 - sp.E),
            ((), (F(3), F(1), F(2)), 1 - sp.E - sp.log(2)),
        ],
        "empty_undefined": False,
        "outside": [((), (F(0), F(0), F(0))), ((), (F(0), F(0), F(-1)))],
        "claims": [
            (
                "stats.gumbel_l.logpdf(c, 0, 1)",
                "stats.gumbel_l.logpdf(c)",
                None,
                {"PROVED"},
            ),
            (
                (
                    "anp.sum(x - d) / e - anp.sum(anp.exp((x - d) / e))"
                    " - anp.size(x) * anp.log(e)"
                ),
                "anp.sum(stats.gumbel_l.logpdf(x, d, e))",
                "positive_e",
                {"PROVED"},
            ),
            ("stats.gumbel_l.logpdf(c, d, e)", "c", "positive_e", {"UNKNOWN"}),
            (
                "stats.gumbel_l.logpdf(c, d, e)",
                "stats.gumbel_l.logpdf(c, d, e) + 0",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    "scipy.stats.gumbel_l.pdf": {
        "call": "stats.gumbel_l.pdf(c, d, e)",
        "scalars": 3,
        "points": [
            ((), (F(0), F(0), F(1)), sp.exp(-1)),
            ((), (F(1), F(0), F(1)), sp.exp(1 - sp.E)),
            ((), (F(3), F(1), F(2)), sp.exp(1 - sp.E - sp.log(2))),
        ],
        "empty_undefined": False,
        "outside": [((), (F(0), F(0), F(0))), ((), (F(0), F(0), F(-1)))],
        "claims": [
            ("stats.gumbel_l.pdf(c, 0, 1)", "stats.gumbel_l.pdf(c)", None, {"PROVED"}),
            (
                "anp.exp(stats.gumbel_l.logpdf(c, d, e))",
                "stats.gumbel_l.pdf(c, d, e)",
                "positive_e",
                {"PROVED"},
            ),
            ("stats.gumbel_l.pdf(c, d, e)", "c", "positive_e", {"UNKNOWN"}),
            (
                "stats.gumbel_l.pdf(c, d, e)",
                "stats.gumbel_l.pdf(c, d, e) + 0",
                None,
                {"UNKNOWN"},
            ),
        ],
    },
    # jax.lax functions that are not axiom.numpy functions under another name.
    "lax.rsqrt": {
        "call": "lax.rsqrt(c)",
        "points": [((), F(4), F(1, 2)), ((), F(1), F(1)), ((), F(2), 1 / sp.sqrt(2))],
        "empty_undefined": False,
        "outside": [((), F(0)), ((), F(-1))],
        "claims": [
            ("1 / anp.sqrt(c)", "lax.rsqrt(c)", "positive", {"PROVED"}),
            ("lax.rsqrt(c) * lax.rsqrt(c)", "1 / c", "positive", {"PROVED"}),
            ("lax.rsqrt(c)", "c", "positive", {"UNKNOWN"}),
        ],
    },
    # The exponent is a Python int, as in JAX; negative ones need c != 0.
    "lax.integer_pow": {
        "call": "lax.integer_pow(c, 3)",
        "points": [((), F(2), F(8)), ((), F(-2), F(-8)), ((), F(1, 2), F(1, 8))],
        "empty_undefined": False,
        "claims": [
            ("c * c * c", "lax.integer_pow(c, 3)", None, {"PROVED"}),
            ("lax.integer_pow(c, 2)", "anp.square(c)", None, {"PROVED"}),
            ("1 / (c * c)", "lax.integer_pow(c, -2)", "c_nonzero", {"PROVED"}),
            ("lax.integer_pow(c, 3)", "c", None, {"UNKNOWN"}),
        ],
    },
    # clamp(lo, x, hi): the bounds first, as in jax.lax.
    "lax.clamp": {
        "call": "lax.clamp(d, c, e)",
        "scalars": 3,
        "points": [
            ((), (F(5), F(0), F(1)), F(1)),
            ((), (F(-1), F(0), F(1)), F(0)),
            ((), (F(1, 2), F(0), F(1)), F(1, 2)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.clip(c, d, e)", "lax.clamp(d, c, e)", None, {"PROVED"}),
            ("c", "lax.clamp(d, c, e)", "between", {"PROVED"}),
            ("lax.clamp(d, c, e)", "c", None, {"UNKNOWN"}),
        ],
    },
    "dot": {
        "call": "anp.dot(x, x)",
        "points": [
            ((F(1), F(2), F(6)), F(0), F(41)),
            ((F(1, 2), F(1, 3)), F(0), F(13, 36)),
            ((), F(0), F(0)),
        ],
        "empty_undefined": False,
        "claims": [
            ("anp.sum(x * x)", "anp.dot(x, x)", None, {"PROVED"}),
            ("c * anp.dot(x, x)", "anp.dot(x, c * x)", None, {"PROVED"}),
            ("anp.dot(x, x)", "anp.sum(x)", None, {"UNKNOWN"}),
        ],
    },
    "var": {
        "call": "anp.var(x)",
        "points": [
            ((F(1), F(2), F(6)), F(0), F(14, 3)),
            ((F(1, 2), F(1, 3)), F(0), F(1, 144)),
            ((F(-4),), F(0), F(0)),
        ],
        "empty_undefined": True,
        "claims": [
            ("anp.var(x)", "anp.var(x + c)", "nonempty", {"PROVED"}),
            (
                "anp.var(x)",
                "anp.mean(x * x) - anp.mean(x) * anp.mean(x)",
                "nonempty",
                {"PROVED"},
            ),
            ("anp.var(x)", "anp.mean(x * x)", "nonempty", {"UNKNOWN"}),
            ("anp.var(x)", "anp.var(x + c)", None, {"UNKNOWN"}),
        ],
    },
    "std": {
        "call": "anp.std(x)",
        "points": [
            ((F(1), F(2), F(6)), F(0), sp.sqrt(sp.Rational(14, 3))),
            ((F(1, 2), F(1, 3)), F(0), sp.Rational(1, 12)),
            ((F(-4),), F(0), 0),
        ],
        "empty_undefined": True,
        "claims": [
            ("anp.std(x)", "anp.sqrt(anp.var(x))", "nonempty", {"PROVED"}),
            ("anp.std(x)", "anp.std(x + c)", "nonempty", {"PROVED"}),
            ("anp.std(x)", "anp.var(x)", "nonempty", {"UNKNOWN"}),
        ],
    },
}

GUARDS = {
    "nonempty": "anp.size(x) > 0",
    "nonempty_positive": "(anp.size(x) > 0) & (c > 0)",
    "above_minus_one": "c > -1",
    "at_least_one": "c >= 1",
    "inside_unit": "(c > -1) & (c < 1)",
    "nonnegative": "c >= 0",
    "negative": "c < 0",
    "c_nonzero": "c != 0",
    "d_nonzero": "d != 0",
    "ordered": "d <= e",
    "between": "(d <= c) & (c <= e)",
    "positive": "c > 0",
    "positive_d": "d > 0",
    "positive_e": "e > 0",
    "positive_cd": "(c > 0) & (d > 0)",
    "unit_open": "(c > 0) & (c < 1)",
}
INPUTS = (Var("x", Vector("n")), Var("c", REAL))
SCALARS = (Var("c", REAL), Var("d", REAL), Var("e", REAL))


def _inputs(spec):
    return INPUTS[:1] + SCALARS[: spec.get("scalars", 1)]


def _scalars(spec, value):
    values = value if isinstance(value, tuple) else (value,)
    count = spec.get("scalars", 1)
    return values + (F(0),) * (count - len(values))


# AXIOM_OPS=a,b restricts the checks to those functions (the build queue's judge).
REQUESTED = {n for n in os.getenv("AXIOM_OPS", "").split(",") if n}


def _registered(name):
    return ops.composite_named(name) or ops.get(name)


def _active():
    """Reference entries whose function is written, restricted to AXIOM_OPS if set."""
    return [
        n
        for n in REDUCTIONS
        if _registered(n) is not None and (not REQUESTED or n in REQUESTED)
    ]


def _function(name, body, inputs=INPUTS):
    """A Python function of the inputs with this body, with readable source."""
    name = name.replace(".", "_")  # Dotted names such as nn.relu.
    source = f"def {name}({', '.join(v.name for v in inputs)}):\n    return {body}\n"
    path = f"<axiom-reduction-{name}>"
    linecache.cache[path] = (len(source), None, source.splitlines(True), path)
    scope = dict(SCOPE)
    exec(compile(source, path, "exec"), scope)  # noqa: S102  Trusted test text.
    return scope[name]


def _implementation(name, body, inputs=INPUTS):
    """An @ax.implements function of the inputs with this body, and its spec."""
    name = name.replace(".", "_")
    names = [v.name for v in inputs]
    typed = ", ".join(['x: ax.Vector["n"]'] + [f"{n}: ax.Real" for n in names[1:]])
    source = f"""
@ax.spec
def {name}_spec({typed}):
    return {body}

@ax.implements({name}_spec)
def {name}({", ".join(names)}):
    return {body}
"""
    path = f"<axiom-reduction-{name}>"
    linecache.cache[path] = (len(source), None, source.splitlines(True), path)
    scope = dict(SCOPE)
    exec(compile(source, path, "exec"), scope)  # noqa: S102  Trusted test text.
    return scope[name]


class Registry(unittest.TestCase):
    def test_setup_fetches_vector_proof_modules(self):
        # LIBRARY.md's setup command must fetch what vector proofs import.
        from pathlib import Path

        from axiom.backends.lean import imports_for

        text = (Path(__file__).parents[1] / "LIBRARY.md").read_text(encoding="utf-8")
        command = text[text.index("lake exe cache get") :].split("```")[0].split()
        for line in imports_for(INPUTS).splitlines():
            module = line.removeprefix("import ")
            if module.startswith("Mathlib.") and module != "Mathlib.Basic.Real.Basic":
                self.assertIn(module, command)

    def test_every_composite_has_a_reference(self):
        self.assertLessEqual(set(ops.composite_names()), set(REDUCTIONS))
        for name in ops.composite_names():
            self.assertIs(ops.public(name), ops.composite_named(name))

    def test_requested_functions_are_checked(self):
        # A requested entry is never skipped: its function must exist.
        for name in REQUESTED & set(REDUCTIONS):
            self.assertIsNotNone(_registered(name), f"{name} is not registered")


class Layers(unittest.TestCase):
    def test_exact_values(self):
        for name, spec in ((n, REDUCTIONS[n]) for n in _active()):
            inputs = _inputs(spec)
            f = _function(f"{name}_exact", spec["call"], inputs)
            traced = capture(f, inputs)
            read = from_source(f, inputs)
            for vector, scalar, value in spec["points"]:
                args = (vector, *_scalars(spec, scalar))
                # The entries of numpy.eye are floats, so this can be 0.0.
                self.assertEqual(float(sp.simplify(f(*args) - value)), 0)
                for program in (traced, read):
                    got = exact_evaluate(program.body, dict(zip(inputs, args)))
                    self.assertEqual(sp.simplify(got - value), 0)
            outside = [(vector, s) for vector, s in spec.get("outside", [])]
            if spec["empty_undefined"]:
                outside.append(((), F(0)))
            for vector, scalar in outside:
                args = (vector, *_scalars(spec, scalar))
                for program in (traced, read):
                    with self.assertRaises(DomainError, msg=(name, args)):
                        exact_evaluate(program.body, dict(zip(inputs, args)))

    def test_numpy_agrees(self):
        import numpy as np

        for name, spec in ((n, REDUCTIONS[n]) for n in _active()):
            f = _function(f"{name}_numpy", spec["call"], _inputs(spec))
            for vector, scalar, value in spec["points"]:
                scalars = (float(v) for v in _scalars(spec, scalar))
                got = f(np.array([float(v) for v in vector]), *scalars)
                self.assertAlmostEqual(float(got), float(sp.N(value, 30)), places=12)


@unittest.skipUnless(find_spec("jax") and find_spec("numpy"), "requires JAX")
class Execution(unittest.TestCase):
    def test_kernels_and_validity(self):
        import numpy as np

        for name, spec in ((n, REDUCTIONS[n]) for n in _active()):
            kernel = ax.jit(_implementation(f"{name}_jit", spec["call"], _inputs(spec)))
            for vector, scalar, value in spec["points"]:
                scalars = (np.float64(v) for v in _scalars(spec, scalar))
                args = (np.array([float(v) for v in vector]), *scalars)
                expected = float(sp.N(value, 30))
                self.assertAlmostEqual(float(kernel(*args)), expected, places=5)
                valid, got = kernel.checked(*args)
                self.assertTrue(bool(valid))
                self.assertAlmostEqual(float(got), expected, places=5)
            outside = spec.get("checked_outside", spec.get("outside", []))
            if spec["empty_undefined"]:
                outside = [*outside, ((), F(0))]
            for vector, scalar in outside:
                scalars = (np.float64(v) for v in _scalars(spec, scalar))
                args = (np.array([float(v) for v in vector]), *scalars)
                valid, _ = kernel.checked(*args)
                self.assertFalse(bool(valid), (name, vector, scalar))


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_claims(self):
        for name, spec in ((n, REDUCTIONS[n]) for n in _active()):
            inputs = _inputs(spec)
            for k, (reference, implementation, guard, expected) in enumerate(
                spec["claims"]
            ):
                ref = from_source(
                    _function(f"{name}{k}_ref", reference, inputs), inputs
                )
                imp = capture(
                    _function(f"{name}{k}_imp", implementation, inputs), inputs
                )
                requires = (
                    None
                    if guard is None
                    else capture(
                        _function(f"{name}{k}_guard", GUARDS[guard], inputs), inputs
                    )
                )
                report = ax.verify(imp, against=ref, requires=requires)
                self.assertIn(report.status, expected, (name, k, report.diagnostics))


def _total_on_vectors(x, c):
    return anp.sum(anp.exp(x + c))


def _factored(x, c):
    return anp.exp(c) * anp.sum(anp.exp(x))


def _partial_on_vectors(x, c):
    return anp.sum(anp.log(x))


def _scaled_sum(x, c):
    return anp.sum(x) / c


def _sum_scaled(x, c):
    return anp.sum(x / c)


def _nonzero(x, c):
    return c != 0


class SymbolicVectors(unittest.TestCase):
    """Functions apply entrywise to vectors of any length n."""

    def test_layers(self):
        x, c = INPUTS
        point = {x: (F(0), F(1)), c: F(0)}
        for program in (
            capture(_total_on_vectors, INPUTS),
            from_source(_total_on_vectors, INPUTS),
        ):
            got = exact_evaluate(program.body, point)
            self.assertEqual(sp.simplify(got - (1 + sp.E)), 0)
        # A partial function needs its condition at every entry.
        for read in (capture, from_source):
            program = read(_partial_on_vectors, INPUTS)
            got = exact_evaluate(program.body, {x: (F(1), F(1)), c: F(0)})
            self.assertEqual(sp.simplify(got), 0)
            with self.assertRaises(DomainError):
                exact_evaluate(program.body, {x: (F(1), F(0)), c: F(0)})

    def test_division_by_a_scalar(self):
        x, c = INPUTS
        for read in (capture, from_source):
            program = read(_sum_scaled, INPUTS)
            got = exact_evaluate(program.body, {x: (F(1), F(2)), c: F(4)})
            self.assertEqual(got, F(3, 4))
            with self.assertRaises(DomainError):
                exact_evaluate(program.body, {x: (F(1),), c: F(0)})

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_division_proof(self):
        reference = from_source(_scaled_sum, INPUTS)
        implementation = capture(_sum_scaled, INPUTS)
        guard = capture(_nonzero, INPUTS)
        report = ax.verify(implementation, against=reference, requires=guard)
        self.assertEqual(report.status, "PROVED", report.diagnostics)
        report = ax.verify(implementation, against=reference)
        self.assertEqual(report.status, "UNKNOWN", report.diagnostics)

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_proof(self):
        report = ax.verify(
            capture(_total_on_vectors, INPUTS), against=from_source(_factored, INPUTS)
        )
        self.assertEqual(report.status, "PROVED", report.diagnostics)
