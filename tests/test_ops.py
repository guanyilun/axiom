"""Every registered elementwise function behaves the same in every layer.

SPECS is the reference for each function: points inside and outside its
domain with exact values, and Lean claims with their expected outcomes. The
checks below are generic, so a new function needs only its entry here.
"""

import linecache
import os
import unittest
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path

import sympy as sp

import axiom as ax
import axiom.numpy as anp
from axiom import lax, nn, ops
from axiom.backends.exact import DomainError
from axiom.backends.exact import evaluate as exact_evaluate
from axiom.core import REAL, Index, Matrix, Pointwise, Var, Vector, obligations
from axiom.equivalence import _compile
from axiom.frontends.tracing import capture
from axiom.scipy import special, stats

# Names call texts may use.
SCOPE = {
    "ax": ax,
    "anp": anp,
    "lax": lax,
    "nn": nn,
    "special": special,
    "stats": stats,
}

# name -> the call as source text over x and y (default anp.<name>(x)),
# points inside the domain with exact values, points outside it, and Lean
# claims. A point is x, with y = 0, or a pair (x, y). A claim is (spec body,
# implementation body, guard or None, expected status set). Bodies use x and
# y; the guard is a comparison.
SPECS = {
    "sqrt": {
        "inside": [
            (Fraction(9, 4), sp.Rational(3, 2)),
            (Fraction(2), sp.sqrt(2)),
            (0, 0),
        ],
        "outside": [Fraction(-1, 3)],
        "claims": [
            ("x", "anp.sqrt(x) * anp.sqrt(x)", "x >= 0", {"PROVED"}),
            ("anp.sqrt(x * x + y * y)", "anp.sqrt(y * y + x * x)", None, {"PROVED"}),
            ("x", "anp.sqrt(x) * anp.sqrt(x)", None, {"UNKNOWN", "REFUTED"}),
            ("x", "anp.sqrt(x)", "x >= 0", {"UNKNOWN", "REFUTED"}),
            # Proves only if the definedness condition is missing.
            ("anp.sqrt(x)", "anp.sqrt(x) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "abs": {
        "inside": [(Fraction(-3, 2), sp.Rational(3, 2)), (0, 0), (Fraction(2), 2)],
        "outside": [],
        "claims": [
            ("anp.abs(x * y)", "anp.abs(x) * anp.abs(y)", None, {"PROVED"}),
            ("x * x", "anp.abs(x) * anp.abs(x)", None, {"PROVED"}),
            ("x", "anp.abs(x)", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "exp": {
        "inside": [
            (0, 1),
            (Fraction(1), sp.E),
            (Fraction(-1, 2), sp.exp(sp.Rational(-1, 2))),
        ],
        "outside": [],
        "claims": [
            ("anp.exp(x + y)", "anp.exp(x) * anp.exp(y)", None, {"PROVED"}),
            ("x + 1", "anp.exp(x)", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "log": {
        "inside": [
            (Fraction(1), 0),
            (Fraction(2), sp.log(2)),
            (Fraction(1, 3), -sp.log(3)),
        ],
        "outside": [Fraction(0), Fraction(-1, 2)],
        "claims": [
            ("anp.log(x * x)", "anp.log(x) + anp.log(x)", "x > 0", {"PROVED"}),
            (
                "anp.log(x * y)",
                "anp.log(x) + anp.log(y)",
                "x > 0 and y > 0",
                {"PROVED"},
            ),
            # y may be negative, so log y is undefined.
            ("anp.log(x * y)", "anp.log(x) + anp.log(y)", "x > 0", {"UNKNOWN"}),
            ("anp.log(x)", "anp.log(x) + 0", "0 < x < 1", {"PROVED"}),
            ("x - 1", "anp.log(x)", "x > 0", {"UNKNOWN", "REFUTED"}),
            # Lean's log is total, so this proves only if the domain is missing.
            ("anp.log(x)", "anp.log(x) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "sin": {
        "inside": [
            (0, 0),
            (Fraction(1), sp.sin(1)),
            (Fraction(-1, 2), -sp.sin(sp.Rational(1, 2))),
        ],
        "outside": [],
        "claims": [
            (
                "1",
                "anp.sin(x) * anp.sin(x) + anp.cos(x) * anp.cos(x)",
                None,
                {"PROVED"},
            ),
            (
                "anp.sin(x + y)",
                "anp.sin(x) * anp.cos(y) + anp.cos(x) * anp.sin(y)",
                None,
                {"PROVED"},
            ),
            ("x", "anp.sin(x)", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "cos": {
        "inside": [
            (0, 1),
            (Fraction(1), sp.cos(1)),
            (Fraction(-1, 2), sp.cos(sp.Rational(1, 2))),
        ],
        "outside": [],
        "claims": [
            (
                "anp.cos(x + y)",
                "anp.cos(x) * anp.cos(y) - anp.sin(x) * anp.sin(y)",
                None,
                {"PROVED"},
            ),
            ("anp.cos(x)", "anp.cos(0 - x)", None, {"PROVED"}),
            ("anp.sin(x)", "anp.sin(0 - x)", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "tan": {
        "inside": [
            (0, 0),
            (Fraction(1), sp.tan(1)),
            (Fraction(-1, 2), -sp.tan(sp.Rational(1, 2))),
        ],
        # cos x = 0 only at irrational x, so floating-point kernels never see it.
        "outside": [sp.pi / 2, -3 * sp.pi / 2],
        "checked_outside": [],
        "claims": [
            ("anp.tan(x)", "anp.sin(x) / anp.cos(x)", "anp.cos(x) != 0", {"PROVED"}),
            ("0 - anp.tan(x)", "anp.tan(0 - x)", "anp.cos(x) != 0", {"PROVED"}),
            ("anp.tan(x)", "anp.sin(x)", "anp.cos(x) != 0", {"UNKNOWN", "REFUTED"}),
            ("anp.tan(x)", "anp.tan(x) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "sinh": {
        "inside": [
            (0, 0),
            (Fraction(1), sp.sinh(1)),
            (Fraction(-1, 2), -sp.sinh(sp.Rational(1, 2))),
        ],
        "outside": [],
        "claims": [
            ("0 - anp.sinh(x)", "anp.sinh(0 - x)", None, {"PROVED"}),
            ("anp.sinh(x)", "(anp.exp(x) - anp.exp(0 - x)) / 2", None, {"PROVED"}),
            ("anp.sinh(x)", "x", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "cosh": {
        "inside": [
            (0, 1),
            (Fraction(1), sp.cosh(1)),
            (Fraction(-1, 2), sp.cosh(sp.Rational(1, 2))),
        ],
        "outside": [],
        "claims": [
            ("anp.cosh(x)", "anp.cosh(0 - x)", None, {"PROVED"}),
            ("anp.cosh(x)", "(anp.exp(x) + anp.exp(0 - x)) / 2", None, {"PROVED"}),
            (
                "1",
                "anp.cosh(x) * anp.cosh(x) - anp.sinh(x) * anp.sinh(x)",
                None,
                {"PROVED"},
            ),
            ("anp.cosh(x)", "1", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "tanh": {
        "inside": [
            (0, 0),
            (Fraction(1), sp.tanh(1)),
            (Fraction(-1, 2), -sp.tanh(sp.Rational(1, 2))),
        ],
        "outside": [],
        "claims": [
            ("0 - anp.tanh(x)", "anp.tanh(0 - x)", None, {"PROVED"}),
            ("anp.tanh(x)", "anp.sinh(x) / anp.cosh(x)", None, {"PROVED"}),
            ("anp.tanh(x)", "x", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "arctan": {
        "inside": [
            (0, 0),
            (Fraction(1), sp.pi / 4),
            (Fraction(-1), -sp.pi / 4),
        ],
        "outside": [],
        "claims": [
            ("0 - anp.arctan(x)", "anp.arctan(0 - x)", None, {"PROVED"}),
            ("x", "anp.tan(anp.arctan(x))", None, {"PROVED"}),
            ("anp.arctan(x)", "x", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "log2": {
        "inside": [
            (Fraction(8), 3),
            (Fraction(1, 2), -1),
            (Fraction(3), sp.log(3) / sp.log(2)),
        ],
        "outside": [Fraction(0), Fraction(-1)],
        "claims": [
            (
                "anp.log2(x * y)",
                "anp.log2(x) + anp.log2(y)",
                "x > 0 and y > 0",
                {"PROVED"},
            ),
            ("anp.log2(x)", "anp.log(x) / anp.log(2)", "x > 0", {"PROVED"}),
            ("anp.log2(x)", "anp.log(x)", "x > 0", {"UNKNOWN", "REFUTED"}),
            ("anp.log2(x)", "anp.log2(x) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "log10": {
        "inside": [
            (Fraction(100), 2),
            (Fraction(1, 10), -1),
            (Fraction(2), sp.log(2) / sp.log(10)),
        ],
        "outside": [Fraction(0), Fraction(-1)],
        "claims": [
            (
                "anp.log10(x * y)",
                "anp.log10(x) + anp.log10(y)",
                "x > 0 and y > 0",
                {"PROVED"},
            ),
            ("anp.log10(x)", "anp.log(x) / anp.log(10)", "x > 0", {"PROVED"}),
            ("anp.log10(x)", "anp.log(x)", "x > 0", {"UNKNOWN", "REFUTED"}),
            ("anp.log10(x)", "anp.log10(x) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "arcsin": {
        "inside": [
            (0, 0),
            (Fraction(1, 2), sp.pi / 6),
            (Fraction(-1), -sp.pi / 2),
            (Fraction(1), sp.pi / 2),
        ],
        "outside": [Fraction(2), Fraction(-3, 2)],
        "claims": [
            ("x", "anp.sin(anp.arcsin(x))", "-1 <= x <= 1", {"PROVED"}),
            ("0 - anp.arcsin(x)", "anp.arcsin(0 - x)", "-1 <= x <= 1", {"PROVED"}),
            ("anp.arcsin(x)", "x", "-1 <= x <= 1", {"UNKNOWN", "REFUTED"}),
            ("anp.arcsin(x)", "anp.arcsin(x) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "arccos": {
        "inside": [
            (Fraction(1), 0),
            (Fraction(0), sp.pi / 2),
            (Fraction(1, 2), sp.pi / 3),
            (Fraction(-1), sp.pi),
        ],
        "outside": [Fraction(2), Fraction(-2)],
        "claims": [
            ("x", "anp.cos(anp.arccos(x))", "-1 <= x <= 1", {"PROVED"}),
            (
                "anp.arccos(x)",
                "anp.arccos(0) - anp.arcsin(x)",
                "-1 <= x <= 1",
                {"PROVED"},
            ),
            ("anp.arccos(x)", "anp.arcsin(x)", "-1 <= x <= 1", {"UNKNOWN", "REFUTED"}),
            ("anp.arccos(x)", "anp.arccos(x) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "arcsinh": {
        "inside": [
            (0, 0),
            (Fraction(1), sp.asinh(1)),
            (Fraction(-1, 2), -sp.asinh(sp.Rational(1, 2))),
        ],
        "outside": [],
        "claims": [
            ("x", "anp.sinh(anp.arcsinh(x))", None, {"PROVED"}),
            ("0 - anp.arcsinh(x)", "anp.arcsinh(0 - x)", None, {"PROVED"}),
            ("anp.arcsinh(x)", "x", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "arccosh": {
        "inside": [
            (Fraction(1), 0),
            (Fraction(5, 4), sp.log(2)),
            (Fraction(2), sp.acosh(2)),
        ],
        "outside": [Fraction(1, 2), Fraction(-2)],
        "claims": [
            ("x", "anp.cosh(anp.arccosh(x))", "x >= 1", {"PROVED"}),
            (
                "anp.arccosh(x)",
                "anp.log(x + anp.sqrt(x * x - 1))",
                "x >= 1",
                {"PROVED"},
            ),
            ("anp.arccosh(x)", "x", "x >= 1", {"UNKNOWN", "REFUTED"}),
            ("anp.arccosh(x)", "anp.arccosh(x) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "arctanh": {
        "inside": [
            (0, 0),
            (Fraction(1, 2), sp.log(3) / 2),
            (Fraction(-1, 2), -sp.log(3) / 2),
        ],
        "outside": [Fraction(1), Fraction(-1), Fraction(2)],
        "claims": [
            ("x", "anp.tanh(anp.arctanh(x))", "-1 < x < 1", {"PROVED"}),
            (
                "anp.arctanh(x)",
                "anp.log((1 + x) / (1 - x)) / 2",
                "-1 < x < 1",
                {"PROVED"},
            ),
            ("anp.arctanh(x)", "x", "-1 < x < 1", {"UNKNOWN", "REFUTED"}),
            ("anp.arctanh(x)", "anp.arctanh(x) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "sign": {
        "inside": [(Fraction(-3, 2), -1), (0, 0), (Fraction(2), 1)],
        "outside": [],
        "claims": [
            ("x", "anp.sign(x) * anp.abs(x)", None, {"PROVED"}),
            ("anp.abs(x)", "anp.sign(x) * x", None, {"PROVED"}),
            ("anp.sign(x * y)", "anp.sign(x) * anp.sign(y)", None, {"PROVED"}),
            ("anp.sign(x)", "1", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "deg2rad": {
        "inside": [(Fraction(180), sp.pi), (Fraction(90), sp.pi / 2), (0, 0)],
        "outside": [],
        "claims": [
            ("anp.deg2rad(x + y)", "anp.deg2rad(x) + anp.deg2rad(y)", None, {"PROVED"}),
            (
                "anp.sin(anp.deg2rad(x))",
                "anp.sin(anp.deg2rad(x + 360))",
                None,
                {"PROVED"},
            ),
            ("anp.deg2rad(x)", "x", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "rad2deg": {
        "inside": [(Fraction(1), 180 / sp.pi), (Fraction(-2), -360 / sp.pi), (0, 0)],
        "outside": [],
        "claims": [
            ("x", "anp.rad2deg(anp.deg2rad(x))", None, {"PROVED"}),
            ("anp.rad2deg(x * y)", "anp.rad2deg(x) * y", None, {"PROVED"}),
            ("anp.rad2deg(x)", "x", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "floor": {
        "inside": [
            (Fraction(3, 2), 1),
            (Fraction(-3, 2), -2),
            (Fraction(2), 2),
            (0, 0),
        ],
        "outside": [],
        "claims": [
            ("anp.floor(x) + 1", "anp.floor(x + 1)", None, {"PROVED"}),
            ("anp.floor(x)", "anp.floor(anp.floor(x))", None, {"PROVED"}),
            ("anp.floor(x)", "x", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "ceil": {
        "inside": [(Fraction(3, 2), 2), (Fraction(-3, 2), -1), (Fraction(2), 2)],
        "outside": [],
        "claims": [
            ("anp.ceil(x)", "0 - anp.floor(0 - x)", None, {"PROVED"}),
            ("anp.ceil(x) + 1", "anp.ceil(x + 1)", None, {"PROVED"}),
            ("anp.ceil(x)", "anp.floor(x)", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "sinc": {
        "inside": [
            (0, 1),
            # Not x = 1: sin(pi) is 0 exactly but about 1e-16 in floating
            # point, which no relative tolerance accepts.
            (Fraction(1, 3), 3 * sp.sqrt(3) / (2 * sp.pi)),
            (Fraction(1, 2), 2 / sp.pi),
            (Fraction(-1, 2), 2 / sp.pi),
        ],
        "outside": [],
        "claims": [
            ("anp.sinc(x)", "anp.sinc(0 - x)", None, {"PROVED"}),
            # Proves only if sinc is total, including at 0.
            ("anp.sinc(x)", "anp.sinc(x) + 0", None, {"PROVED"}),
            ("anp.sinc(x)", "1", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "cbrt": {
        "inside": [
            (Fraction(8), 2),
            (Fraction(-27, 8), sp.Rational(-3, 2)),
            (0, 0),
            (Fraction(2), sp.cbrt(2)),
        ],
        "outside": [],
        "claims": [
            ("0 - anp.cbrt(x)", "anp.cbrt(0 - x)", None, {"PROVED"}),
            ("x", "anp.cbrt(x) * anp.cbrt(x) * anp.cbrt(x)", None, {"PROVED"}),
            ("anp.cbrt(x)", "x", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    # Real powers of a positive base. The domain is x > 0, narrower than
    # NumPy's (which also allows a zero base with a positive exponent and a
    # negative base with an integer exponent); integer powers are x ** k.
    "power": {
        "call": "anp.power(x, y)",
        "inside": [
            ((Fraction(2), Fraction(3)), 8),
            ((Fraction(4), Fraction(1, 2)), 2),
            ((Fraction(9), Fraction(-1, 2)), sp.Rational(1, 3)),
            ((Fraction(2), Fraction(1, 2)), sp.sqrt(2)),
        ],
        "outside": [(Fraction(-1), Fraction(1, 2)), (Fraction(0), Fraction(-1))],
        "claims": [
            ("anp.power(x, y + 1)", "anp.power(x, y) * x", "x > 0", {"PROVED"}),
            ("anp.log(anp.power(x, y))", "y * anp.log(x)", "x > 0", {"PROVED"}),
            ("x * x", "anp.power(x, 2)", "x > 0", {"PROVED"}),
            ("anp.power(x, y)", "x * y", "x > 0", {"UNKNOWN", "REFUTED"}),
            ("anp.power(x, y)", "anp.power(x, y) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    # scipy.special functions with a value at 0 that their formula lacks.
    "copysign": {
        "call": "anp.copysign(x, y)",
        "inside": [
            ((Fraction(3), Fraction(-1)), -3),
            ((Fraction(-3), Fraction(2)), 3),
            ((Fraction(-2), Fraction(0)), 2),
            ((Fraction(1, 2), Fraction(-1, 2)), Fraction(-1, 2)),
        ],
        "outside": [],
        "claims": [
            ("anp.abs(x)", "anp.abs(anp.copysign(x, y))", None, {"PROVED"}),
            ("x", "anp.copysign(x, x)", None, {"PROVED"}),
            ("anp.copysign(x, y)", "x", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    # jax.lax.round rounds halves away from zero (numpy.round rounds them to
    # even), so it is a function of its own, exported only at lax.round.
    "lax_round": {
        "path": "lax.round",
        "call": "lax.round(x)",
        "inside": [
            (Fraction(1, 2), 1),
            (Fraction(-1, 2), -1),
            (Fraction(5, 2), 3),
            (Fraction(6, 5), 1),
            (Fraction(-7, 5), -1),
        ],
        "outside": [],
        "claims": [
            ("anp.floor(x + 1 / 2)", "lax.round(x)", "0 <= x", {"PROVED"}),
            ("0 - lax.round(x)", "lax.round(0 - x)", None, {"PROVED"}),
            ("lax.round(x)", "x", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "logit": {
        "path": "scipy.special.logit",
        "call": "special.logit(x)",
        "inside": [
            (Fraction(1, 2), 0),
            (Fraction(1, 4), -sp.log(3)),
            (Fraction(3, 4), sp.log(3)),
        ],
        "outside": [Fraction(0), Fraction(1), Fraction(2)],
        "claims": [
            (
                "anp.log(x) - anp.log(1 - x)",
                "special.logit(x)",
                "0 < x < 1",
                {"PROVED"},
            ),
            ("x", "special.logit(anp.sigmoid(x))", None, {"PROVED"}),
            ("special.logit(x)", "x", "0 < x < 1", {"UNKNOWN", "REFUTED"}),
            ("special.logit(x)", "special.logit(x) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "entr": {
        "path": "scipy.special.entr",
        "call": "special.entr(x)",
        "inside": [(Fraction(1), 0), (Fraction(1, 2), sp.log(2) / 2), (0, 0)],
        "outside": [Fraction(-1)],
        "claims": [
            ("0 - x * anp.log(x)", "special.entr(x)", "x > 0", {"PROVED"}),
            ("0", "special.entr(0)", None, {"PROVED"}),
            ("special.entr(x)", "x", "x > 0", {"UNKNOWN", "REFUTED"}),
            ("special.entr(x)", "special.entr(x) + 0", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "xlogy": {
        "path": "scipy.special.xlogy",
        "call": "special.xlogy(x, y)",
        "inside": [
            ((Fraction(0), Fraction(-1)), 0),
            ((Fraction(2), Fraction(1)), 0),
            ((Fraction(3), Fraction(2)), 3 * sp.log(2)),
        ],
        "outside": [(Fraction(1), Fraction(-1)), (Fraction(1), Fraction(0))],
        "claims": [
            ("x * anp.log(y)", "special.xlogy(x, y)", "y > 0", {"PROVED"}),
            ("0", "special.xlogy(0, y)", None, {"PROVED"}),
            ("x * anp.log(y)", "special.xlogy(x, y)", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "xlog1py": {
        "path": "scipy.special.xlog1py",
        "call": "special.xlog1py(x, y)",
        "inside": [
            ((Fraction(0), Fraction(-2)), 0),
            ((Fraction(2), Fraction(0)), 0),
            ((Fraction(3), Fraction(1)), 3 * sp.log(2)),
        ],
        "outside": [(Fraction(1), Fraction(-2)), (Fraction(1), Fraction(-1))],
        "claims": [
            ("special.xlogy(x, 1 + y)", "special.xlog1py(x, y)", "y > -1", {"PROVED"}),
            ("0", "special.xlog1py(0, y)", None, {"PROVED"}),
            (
                "x * anp.log(1 + y)",
                "special.xlog1py(x, y)",
                None,
                {"UNKNOWN", "REFUTED"},
            ),
        ],
    },
    "rel_entr": {
        "path": "scipy.special.rel_entr",
        "call": "special.rel_entr(x, y)",
        "inside": [
            ((Fraction(1), Fraction(1)), 0),
            ((Fraction(0), Fraction(2)), 0),
            ((Fraction(0), Fraction(0)), 0),
            ((Fraction(2), Fraction(1)), 2 * sp.log(2)),
        ],
        "outside": [(Fraction(-1), Fraction(1)), (Fraction(1), Fraction(0))],
        "claims": [
            (
                "x * anp.log(x) - x * anp.log(y)",
                "special.rel_entr(x, y)",
                "x > 0 and y > 0",
                {"PROVED"},
            ),
            ("0", "special.rel_entr(x, x)", "x >= 0", {"PROVED"}),
            ("special.rel_entr(x, y)", "x", "x > 0 and y > 0", {"UNKNOWN", "REFUTED"}),
        ],
    },
    # Defined for x > 0, narrower than SciPy at x = 0 (as power's domain).
    "boxcox": {
        "path": "scipy.special.boxcox",
        "call": "special.boxcox(x, y)",
        "inside": [
            ((Fraction(1), Fraction(0)), 0),
            ((Fraction(4), Fraction(1, 2)), 2),
            ((Fraction(2), Fraction(0)), sp.log(2)),
            ((Fraction(3), Fraction(2)), 4),
        ],
        "outside": [(Fraction(-1), Fraction(1)), (Fraction(0), Fraction(0))],
        "claims": [
            ("anp.log(x)", "special.boxcox(x, 0)", "x > 0", {"PROVED"}),
            ("x - 1", "special.boxcox(x, 1)", "x > 0", {"PROVED"}),
            ("special.boxcox(x, y)", "anp.log(x)", "x > 0", {"UNKNOWN", "REFUTED"}),
            (
                "special.boxcox(x, y)",
                "special.boxcox(x, y) + 0",
                None,
                {"UNKNOWN", "REFUTED"},
            ),
        ],
    },
    "maximum": {
        "call": "anp.maximum(x, y)",
        "inside": [
            ((Fraction(1, 2), Fraction(3, 2)), sp.Rational(3, 2)),
            ((Fraction(-1), Fraction(-2)), -1),
            ((Fraction(2), Fraction(2)), 2),
        ],
        "outside": [],
        "claims": [
            ("anp.maximum(x, y)", "anp.maximum(y, x)", None, {"PROVED"}),
            ("x", "anp.maximum(x, y)", "x >= y", {"PROVED"}),
            ("x", "anp.maximum(x, y)", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "minimum": {
        "call": "anp.minimum(x, y)",
        "inside": [
            ((Fraction(1, 2), Fraction(3, 2)), sp.Rational(1, 2)),
            ((Fraction(-1), Fraction(-2)), -2),
        ],
        "outside": [],
        "claims": [
            ("x + y", "anp.maximum(x, y) + anp.minimum(x, y)", None, {"PROVED"}),
            ("y", "anp.minimum(x, y)", "x >= y", {"PROVED"}),
            ("x", "anp.minimum(x, y)", None, {"UNKNOWN", "REFUTED"}),
        ],
    },
    "where": {
        "call": "anp.where(x > y, x, y)",
        "inside": [
            ((Fraction(1, 2), Fraction(3, 2)), sp.Rational(3, 2)),
            ((Fraction(3), Fraction(-1)), 3),
        ],
        "outside": [],
        "claims": [
            ("anp.maximum(x, y)", "anp.where(x > y, x, y)", None, {"PROVED"}),
            ("anp.maximum(x, 0)", "anp.where(x > 0, x, 0)", None, {"PROVED"}),
            ("x", "anp.where(x > 0, x, 0)", None, {"UNKNOWN", "REFUTED"}),
            # As in NumPy both branches are evaluated, so sqrt needs x >= 0
            # even where it is not selected.
            (
                "anp.where(x > 0, anp.sqrt(x), 0)",
                "anp.where(x > 0, anp.sqrt(x), 0) + 0",
                None,
                {"UNKNOWN", "REFUTED"},
            ),
        ],
    },
}


# AXIOM_OPS=a,b restricts the checks to those functions (the build queue's judge).
REQUESTED = {n for n in os.getenv("AXIOM_OPS", "").split(",") if n}


def _active():
    """Reference entries whose function is written, restricted to AXIOM_OPS if set.

    An entry may precede its function: the queue adds the entry first.
    """
    return [
        n for n in SPECS if ops.get(n) is not None and (not REQUESTED or n in REQUESTED)
    ]


def _call(name):
    return SPECS[name].get("call", f"anp.{name}(x)")


def _xy(point):
    """A point is a value of x, with y = 0, or a pair (x, y)."""
    return point if isinstance(point, tuple) else (point, Fraction(0))


def _run(name, x, y):
    return eval(_call(name), dict(SCOPE), {"x": x, "y": y})


def _claim(name, spec_body, impl_body, guard):
    """Build an @ax.spec and @ax.implements pair from source text."""
    scope = dict(SCOPE)
    source = f"""
@ax.spec
def {name}_spec(x: ax.Real, y: ax.Real):
    return {spec_body}
"""
    if guard is not None:
        source += f"""
def {name}_guard(x, y):
    return {guard}
"""
    requires = f"requires={name}_guard" if guard else ""
    source += f"""
@ax.implements({name}_spec, {requires})
def {name}_impl(x, y):
    return {impl_body}
"""
    # Axiom reads source through inspect, which also finds it in linecache.
    path = f"<axiom-claim-{name}>"
    linecache.cache[path] = (len(source), None, source.splitlines(True), path)
    exec(compile(source, path, "exec"), scope)  # noqa: S102  Trusted test text.
    return scope[f"{name}_impl"]


class Registry(unittest.TestCase):
    def test_setup_fetches_every_module(self):
        # LIBRARY.md's setup command must fetch what the functions import.
        with open(Path(__file__).parents[1] / "LIBRARY.md", encoding="utf-8") as f:
            text = f.read()
        command = text[text.index("lake exe cache get") :].split("```")[0]
        self.assertIn("print(*ops.all_imports())", command)

    def test_every_function_has_a_reference(self):
        # An elementwise function's reference is here, or in test_reductions'
        # REDUCTIONS when its claims need more than two variables (clip(x, lo,
        # hi)) or a function's own definition backs a scalar entry written there.
        from test_reductions import REDUCTIONS

        self.assertLessEqual(set(ops.names()), set(SPECS) | set(REDUCTIONS))
        for name in ops.names():
            self.assertIs(ops.public(name), ops.get(name))

    def test_aliases_are_the_same_function(self):
        # Every further path of a function (lax.max, nn.sigmoid) is the
        # registered object itself, so it shares its facts and proofs.
        for name in (*ops.names(), *ops.composite_names()):
            for where in ops.paths(name):
                obj = ax
                for part in where.split("."):
                    obj = getattr(obj, part)
                self.assertIs(obj, ops.get(name) or ops.composite_named(name), where)

    def test_requested_functions_are_checked(self):
        # A requested entry is never skipped: its elementwise function must exist.
        for name in REQUESTED & set(SPECS):
            self.assertIsNotNone(
                ops.get(name), f"{name} is not an elementwise function"
            )


class Layers(unittest.TestCase):
    def test_core_sorts_and_domains(self):
        for name in _active():
            fn = ops.get(name)
            for sort in (REAL, Vector(2), Matrix(2, 2)):
                args = tuple(
                    Var(f"a{k}", sort if p is REAL else p)
                    for k, p in enumerate(fn.params)
                )
                node = Pointwise(name, args)
                self.assertEqual(node.sort, sort)
                indices = (
                    (None,)
                    if sort is REAL
                    else tuple(range(2))
                    if isinstance(sort, Vector)
                    else tuple((i, j) for i in range(2) for j in range(2))
                )
                expected = tuple(
                    c
                    for i in indices
                    for c in [
                        fn.domain(
                            *(
                                a if i is None or a.sort != sort else Index(a, i)
                                for a in args
                            )
                        )
                    ]
                    if c is not None
                )
                self.assertEqual(obligations(node), expected)
            # On a vector of length n the condition holds at every entry.
            symbolic = tuple(
                Var("v", Vector("n")) if p is REAL else Var("b", p) for p in fn.params
            )
            placeholders = tuple(Var(f"t{k}", p) for k, p in enumerate(fn.params))
            node = Pointwise(name, symbolic)
            self.assertEqual(node.sort, Vector("n"))
            total = fn.domain(*placeholders) is None
            self.assertEqual(
                [c.op for c in obligations(node)], [] if total else ["all"]
            )
            with self.assertRaises(TypeError):
                Pointwise(name, (Var("x", REAL),) * (len(fn.params) + 1))

    def test_exact_values(self):
        x, y = Var("x", REAL), Var("y", REAL)
        for name, spec in ((n, SPECS[n]) for n in _active()):
            program = capture(lambda s, t, name=name: _run(name, s, t), (x, y))
            for point, value in spec["inside"]:
                a, b = _xy(point)
                self.assertEqual(sp.simplify(sp.sympify(_run(name, a, b)) - value), 0)
                got = exact_evaluate(program.body, {x: a, y: b})
                self.assertEqual(sp.simplify(sp.sympify(got) - value), 0)
            for point in spec["outside"]:
                a, b = _xy(point)
                with self.assertRaises(ops.OutsideDomain):
                    _run(name, a, b)
                # Programs take rational inputs; irrational points (such as
                # pi / 2 for tan) are checked through the call above.
                if all(isinstance(v, Fraction | int) for v in (a, b)):
                    with self.assertRaises(DomainError):
                        exact_evaluate(program.body, {x: a, y: b})

    def test_source_text(self):
        for name in _active():
            fn = ops.get(name)
            impl = _claim(name, "x", _call(name), None)
            tasks = {}
            _compile(impl, impl.__axiom_impl__, (), tasks, set())
            text = " ".join(tasks[impl].goals)
            self.assertIn(fn.mark or f"({fn.lean} ", text)
            if len(fn.params) == 1:
                self.assertIn(fn.lean_text("x0"), text)
                condition = fn.domain_text("x0")
                if condition is not None:
                    self.assertIn(condition, tasks[impl].goals)


@unittest.skipUnless(find_spec("jax") and find_spec("numpy"), "requires JAX")
class Execution(unittest.TestCase):
    def test_kernels_and_validity(self):
        import numpy as np

        for name, spec in ((n, SPECS[n]) for n in _active()):
            impl = _claim(name, _call(name), _call(name), None)
            kernel = ax.jit(impl)
            for point, value in spec["inside"]:
                a, b = map(float, _xy(point))
                args = (np.float64(a), np.float64(b))
                expected = float(sp.N(value, 30))
                self.assertAlmostEqual(float(kernel(*args)), expected, places=5)
                valid, got = kernel.checked(*args)
                self.assertTrue(bool(valid))
                self.assertAlmostEqual(float(got), expected, places=5)
                report = ax.check_numerics(impl, a, b, rtol=1e-12)
                self.assertEqual(report.status, "PASSED", report)
            for point in spec.get("checked_outside", spec["outside"]):
                a, b = map(float, _xy(point))
                valid, _ = kernel.checked(np.float32(a), np.float32(b))
                self.assertFalse(bool(valid))


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_alias_claims(self):
        # Source programs call an alias as the function itself.
        for spec_body, impl_body in (
            ("anp.maximum(x, y)", "lax.max(x, y)"),
            ("anp.sigmoid(x)", "lax.logistic(x)"),
            ("anp.exp(x) * anp.exp(y)", "lax.exp(x + y)"),
        ):
            impl = _claim("alias", spec_body, impl_body, None)
            self.assertIn(ax.verify(impl).status, {"PROVED", "CHECKED"}, impl_body)

    def test_libraries_prove_their_facts(self):
        # Axiom's own Lean definitions compile alone, and each fact rests only
        # on Lean's standard axioms (no sorry).
        import re

        from axiom.lean import run_lean

        for name in _active():
            op = ops.get(name)
            if op.library is None:
                continue
            text = ops.library_source(op)
            imports = "".join(f"import {m}\n" for m in op.imports)
            for fact in re.findall(r"^theorem (\w+)", text, re.MULTILINE):
                report = run_lean(
                    imports + text + f"\n#print axioms AxiomFn.{fact}\n",
                    f"AxiomFn.{fact}",
                )
                self.assertEqual(
                    report.status, "PROVED", (name, fact, report.diagnostics)
                )

    def test_claims(self):
        for name, spec in ((n, SPECS[n]) for n in _active()):
            for k, (spec_body, impl_body, guard, expected) in enumerate(spec["claims"]):
                impl = _claim(f"{name}{k}", spec_body, impl_body, guard)
                report = ax.verify(impl)
                self.assertIn(report.status, expected, (name, k, report.diagnostics))
