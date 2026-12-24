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
from axiom import lax, nn
from axiom.backends.exact import DomainError, evaluate
from axiom.core import REAL, Var, Vector, shape_of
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


def signature(inputs, annotated=False):
    """The parameters of a program over these inputs."""

    def shape(sort):
        axes = ", ".join(map(repr, shape_of(sort)))
        return f"ax.{type(sort).__name__}[{axes}]" if axes else "ax.Real"

    return ", ".join(
        f"{v.name}: {shape(v.sort)}" if annotated else v.name for v in inputs
    )


def function(name, body, inputs=INPUTS):
    source = f"def {name}({signature(inputs)}):\n    return {body}\n"
    return load(name, source)[name]


def load(name, source):
    path = f"<axiom-claims-{name}>"
    linecache.cache[path] = (len(source), None, source.splitlines(True), path)
    scope = {"ax": ax, "anp": anp, "lax": lax, "nn": nn}
    exec(compile(source, path, "exec"), scope)  # noqa: S102  Trusted test text.
    return scope


def pair(name, reference, implementation, guard, inputs=INPUTS):
    """The claim as @ax.spec and @ax.implements source."""
    requires = "" if guard is None else ", requires=guard"
    return load(
        name,
        f"""
def guard({signature(inputs)}):
    return {guard}

@ax.spec
def reference({signature(inputs, annotated=True)}):
    return {reference}

@ax.implements(reference{requires})
def implementation({signature(inputs)}):
    return {implementation}
""",
    )["implementation"]


def value_at(expr, point, inputs=INPUTS):
    try:
        return evaluate(expr.body, dict(zip(inputs, point, strict=True)))
    except DomainError:
        return "undefined"


def program(name, text, inputs=INPUTS):
    return None if text is None else capture(function(name, text, inputs), inputs)


def numeric(value):
    """An input as a kernel takes it."""
    import numpy as np

    return np.array(value, float) if isinstance(value, tuple) else np.float64(value)


def same(a, b):
    """Whether exact values agree, which may need simplification to see."""
    if a == b:
        return True
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, str) or isinstance(b, str):
        return False
    import sympy as sp

    return sp.simplify(a - b) == 0


class Claims:
    """Checks of CLAIMS, to combine with unittest.TestCase."""

    CLAIMS: tuple = ()
    INPUTS = INPUTS
    POINTS = POINTS
    # Source of the loop invariant of a claim, by the claim's name.
    INVARIANTS: dict = {}  # noqa: RUF012  Constant.
    # Source of what drops in every step of a claim's loop.
    DECREASES: dict = {}  # noqa: RUF012  Constant.

    # Names of claims about loops that do not stop.
    ENDLESS: tuple = ()

    def value(self, expr, point):
        return value_at(expr, point, self.INPUTS)

    def test_frontends_agree(self):
        for name, reference, implementation, guard, proved in self.runs():
            texts = [t for t in (reference, implementation, guard) if t is not None]
            programs = []
            for text in texts:
                f = function(name, text, self.INPUTS)
                traced, read = capture(f, self.INPUTS), from_source(f, self.INPUTS)
                for point in self.POINTS:
                    self.assertEqual(
                        self.value(traced, point), self.value(read, point), name
                    )
                programs.append(traced)
            if not proved:
                continue
            # A claim marked true holds at every point its guard admits.
            for point in self.POINTS:
                if guard is None or self.value(programs[2], point):
                    value = self.value(programs[1], point)
                    self.assertNotEqual(value, "undefined", (name, point))
                    expected = self.value(programs[0], point)
                    self.assertTrue(same(value, expected), (name, point))

    def runs(self):
        """The claims whose implementation has a value or an undefined operation."""
        return [claim for claim in self.CLAIMS if claim[0] not in self.ENDLESS]

    @unittest.skipUnless(find_spec("jax") and find_spec("numpy"), "requires JAX")
    def test_kernels_match_exact_values(self):
        import numpy as np

        for name, reference, implementation, guard, _ in self.runs():
            kernel = ax.jit(pair(name, reference, implementation, guard, self.INPUTS))
            computed = program(name, implementation, self.INPUTS)
            for point in self.POINTS:
                args = tuple(map(numeric, point))
                expected = self.value(computed, point)
                valid, value = kernel.checked(*args)
                self.assertEqual(bool(valid), expected != "undefined", (name, point))
                if expected != "undefined":
                    np.testing.assert_allclose(
                        np.asarray(value), np.array(expected, float), atol=1e-6
                    )

    def hints(self, name):
        given = {
            "invariant": self.INVARIANTS.get(name),
            "decreases": self.DECREASES.get(name),
        }
        return {
            k: eval(v, {"anp": anp, "lax": lax})
            for k, v in given.items()
            if v is not None
        }

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_claims(self):
        chosen = os.getenv("AXIOM_CLAIMS", "").split(",")
        for name, reference, implementation, guard, proved in self.CLAIMS:
            if chosen != [""] and name not in chosen:
                continue
            with self.subTest(name):
                report = ax.verify(
                    program(name, implementation, self.INPUTS),
                    against=program(name, reference, self.INPUTS),
                    requires=program(name, guard, self.INPUTS),
                    **self.hints(name),
                )
                expected = "PROVED" if proved else "UNKNOWN"
                self.assertEqual(report.status, expected, report.diagnostics[-1500:])
