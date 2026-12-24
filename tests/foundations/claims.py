"""Claims over vectors x, y of every length n and reals c, d, stated as source text.

A claim is (name, reference, implementation, guard or None, whether Lean proves
it). The mixin checks a module's CLAIMS in every layer, so a claim marked false
must stay unproved and a claim marked true must hold on the sample points.
"""

import linecache
import os
import unittest
from fractions import Fraction
from importlib.util import find_spec

import axiom as ax
import axiom.numpy as anp
from axiom import lax
from axiom.backends.exact import DomainError, evaluate
from axiom.core import REAL, Var, Vector
from axiom.frontends.python import from_source
from axiom.frontends.tracing import capture

F = Fraction
INPUTS = (
    Var("x", Vector("n")),
    Var("y", Vector("n")),
    Var("c", REAL),
    Var("d", REAL),
)
POINTS = (
    ((F(1), F(4)), (F(2), F(1)), F(1), F(3)),
    ((F(-1), F(4)), (F(2), F(-3)), F(0), F(3)),
    ((F(0),), (F(0),), F(-1), F(2)),
    ((), (), F(1), F(2)),
)


def function(name, body):
    source = f"def {name}(x, y, c, d):\n    return {body}\n"
    return load(name, source)[name]


def load(name, source):
    path = f"<axiom-claims-{name}>"
    linecache.cache[path] = (len(source), None, source.splitlines(True), path)
    scope = {"ax": ax, "anp": anp, "lax": lax}
    exec(compile(source, path, "exec"), scope)  # noqa: S102  Trusted test text.
    return scope


def pair(name, reference, implementation, guard):
    """The claim as @ax.spec and @ax.implements source."""
    requires = "" if guard is None else ", requires=guard"
    return load(
        name,
        f"""
def guard(x, y, c, d):
    return {guard}

@ax.spec
def reference(x: ax.Vector["n"], y: ax.Vector["n"], c: ax.Real, d: ax.Real):
    return {reference}

@ax.implements(reference{requires})
def implementation(x, y, c, d):
    return {implementation}
""",
    )["implementation"]


def value_at(expr, point):
    try:
        return evaluate(expr.body, dict(zip(INPUTS, point, strict=True)))
    except DomainError:
        return "undefined"


def program(name, text):
    return None if text is None else capture(function(name, text), INPUTS)


class Claims:
    """Checks of CLAIMS, to combine with unittest.TestCase."""

    CLAIMS: tuple = ()
    # Source of the loop invariant of a claim, by the claim's name.
    INVARIANTS: dict = {}  # noqa: RUF012  Constant.

    def test_frontends_agree(self):
        for name, reference, implementation, guard, proved in self.CLAIMS:
            texts = [t for t in (reference, implementation, guard) if t is not None]
            programs = []
            for text in texts:
                f = function(name, text)
                traced, read = capture(f, INPUTS), from_source(f, INPUTS)
                for point in POINTS:
                    self.assertEqual(
                        value_at(traced, point), value_at(read, point), name
                    )
                programs.append(traced)
            if not proved:
                continue
            # A claim marked true holds at every point its guard admits.
            for point in POINTS:
                if guard is None or value_at(programs[2], point):
                    value = value_at(programs[1], point)
                    self.assertNotEqual(value, "undefined", (name, point))
                    self.assertEqual(value, value_at(programs[0], point), (name, point))

    @unittest.skipUnless(find_spec("jax") and find_spec("numpy"), "requires JAX")
    def test_kernels_match_exact_values(self):
        import numpy as np

        for name, reference, implementation, guard, _ in self.CLAIMS:
            kernel = ax.jit(pair(name, reference, implementation, guard))
            computed = program(name, implementation)
            for point in POINTS:
                x, y, c, d = point
                args = (
                    np.array([float(v) for v in x]),
                    np.array([float(v) for v in y]),
                    np.float64(c),
                    np.float64(d),
                )
                expected = value_at(computed, point)
                valid, value = kernel.checked(*args)
                self.assertEqual(bool(valid), expected != "undefined", (name, point))
                if expected != "undefined":
                    np.testing.assert_allclose(
                        np.asarray(value), np.array(expected, float), atol=1e-6
                    )

    def invariant(self, name):
        text = self.INVARIANTS.get(name)
        return None if text is None else eval(text, {"anp": anp})

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_claims(self):
        chosen = os.getenv("AXIOM_CLAIMS", "").split(",")
        for name, reference, implementation, guard, proved in self.CLAIMS:
            if chosen != [""] and name not in chosen:
                continue
            with self.subTest(name):
                report = ax.verify(
                    program(name, implementation),
                    against=program(name, reference),
                    requires=program(name, guard),
                    invariant=self.invariant(name),
                )
                expected = "PROVED" if proved else "UNKNOWN"
                self.assertEqual(report.status, expected, report.diagnostics[-1500:])
