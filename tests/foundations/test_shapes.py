"""Rearrangements of fixed-size arrays agree with NumPy and keep their proofs."""

import linecache
import os
import unittest
from importlib.util import find_spec

import axiom as ax
import axiom.numpy as anp
from axiom.core import REAL, Index, Matrix, Rearrange, Var, Vector, obligations

# Calls over a, b of shape (3,), M, N of shape (2, 3) and a real s.
CALLS = (
    "anp.reshape(M, (3, 2))",
    "anp.reshape(M, 6)",
    "anp.reshape(M, (-1, 2))",
    "anp.reshape(M, shape=(6, 1))",
    "anp.reshape(a, (1, 3))",
    "anp.ravel(M)",
    "anp.concatenate((a, b))",
    "anp.concatenate((M, N))",
    "anp.concatenate((M, N), axis=1)",
    "anp.concatenate((M, N), -1)",
    "anp.concatenate((a, b[:1], a))",
    "anp.stack((a, b))",
    "anp.stack((a, b), axis=1)",
    "anp.stack((s, a[0], 2))",
    "anp.hstack((a, b))",
    "anp.hstack((s, a))",
    "anp.hstack((M, N))",
    "anp.vstack((a, b))",
    "anp.vstack((M, a))",
    "anp.flip(a)",
    "anp.flip(M)",
    "anp.flip(M, axis=0)",
    "anp.flip(M, 1)",
    "anp.roll(a, 1)",
    "anp.roll(a, -4)",
    "anp.roll(M, 2)",
    "anp.roll(M, 1, axis=0)",
    "anp.roll(M, shift=1, axis=1)",
    "anp.diff(a)",
    "anp.diff(M)",
    "anp.outer(a, b)",
    "anp.outer(M, a)",
    "anp.repeat(a, 2)",
    "anp.repeat(M, 2)",
    "anp.repeat(M, 2, axis=0)",
    "anp.repeat(M, 3, axis=1)",
    "anp.tile(a, 2)",
    "anp.tile(a, (2, 1))",
    "anp.tile(M, 2)",
    "anp.tile(M, (2, 2))",
    "anp.diagonal(M)",
    "anp.diagonal(M, offset=1)",
    "anp.diag(a)",
    "anp.diag(a, 1)",
    "anp.diag(a, k=-2)",
    "anp.diag(M, 1)",
    "anp.tril(M)",
    "anp.tril(M, 1)",
    "anp.triu(M)",
    "anp.triu(M, k=-1)",
    "anp.pad(a, 1)",
    "anp.pad(a, (0, 2))",
    "anp.pad(M, 1)",
    "anp.pad(M, (1, 0))",
    "anp.pad(M, ((0, 1), (2, 0)))",
    "anp.fliplr(M)",
    "anp.flipud(M)",
    "anp.flipud(a)",
    "anp.rot90(M)",
    "anp.rot90(M, 2)",
    "anp.rot90(M, k=-1)",
    "anp.swapaxes(M, 0, 1)",
    "anp.swapaxes(M, 1, -1)",
    "anp.moveaxis(M, 0, -1)",
    "anp.expand_dims(a, 0)",
    "anp.expand_dims(a, axis=-1)",
    "anp.expand_dims(s, 0)",
    "anp.squeeze(anp.expand_dims(a, 1))",
    "anp.squeeze(anp.expand_dims(a, 0), axis=0)",
    "anp.ediff1d(M)",
    "anp.trapezoid(a)",
    "anp.trace(M)",
    "anp.kron(a, b)",
    "anp.kron(M, N)",
    "anp.convolve(a, b)",
    "anp.convolve(a, anp.concatenate((b, a)))",
    "anp.correlate(anp.concatenate((a, b)), b)",
    "anp.stack((anp.size(M), anp.size(a), anp.mean(M), anp.mean(M @ N.T)))",
    "a[1:]",
    "a[::-1]",
    "a[-2:]",
    "M[:, 1]",
    "M[1, 1:]",
    "M[:, ::2]",
    "M[0:1]",
    "anp.reshape(anp.concatenate((a, b)), (2, 3)) @ M.T",
)

# (reference, implementation, guard or None, whether Lean proves it)
CLAIMS = (
    ("anp.sum(a) + anp.sum(b)", "anp.sum(anp.concatenate((a, b)))", None, True),
    ("anp.sum(a)", "anp.sum(anp.concatenate((a, b)))", None, False),
    ("a[2] - a[0]", "anp.sum(anp.diff(a))", None, True),
    ("a[0] - a[2]", "anp.sum(anp.diff(a))", None, False),
    ("anp.sum(M)", "anp.sum(anp.roll(anp.reshape(M, (3, 2)), 1))", None, True),
    ("M", "anp.flip(anp.flip(M, 0), 0)", None, True),
    ("M", "anp.flip(M)", None, False),
    ("M", "anp.reshape(anp.reshape(M, (3, 2)), (2, 3))", None, True),
    # Reshaping is not transposing.
    ("M.T", "anp.reshape(M, (3, 2))", None, False),
    ("anp.sum(a) * anp.sum(b)", "anp.sum(anp.outer(a, b))", None, True),
    ("anp.stack((M[0], M[1]), axis=1)", "M.T", None, True),
    ("a[::-1] @ b", "a @ b[::-1]", None, True),
    ("anp.sum(M)", "anp.sum(anp.pad(M, 2))", None, True),
    ("M", "anp.tril(M) + anp.triu(M, 1)", None, True),
    ("M", "anp.tril(M) + anp.triu(M)", None, False),
    ("anp.diag(a) @ b", "a * b", None, True),
    ("anp.trace(M @ N.T)", "anp.sum(M * N)", None, True),
    ("anp.convolve(a, b)", "anp.convolve(b, a)", None, True),
    ("anp.correlate(a, b)", "anp.stack((b @ a,))", None, True),
    ("anp.kron(a, b)", "anp.kron(b, a)", None, False),
    ("anp.kron(a, b)", "anp.ravel(anp.outer(a, b))", None, True),
    ("(a[0] + a[2]) / 2 + a[1]", "anp.trapezoid(a)", None, True),
    ("anp.rot90(M, 2)", "anp.flip(M)", None, True),
    # Every entry is evaluated, including those a slice leaves out.
    ("a[:2]", "(a * b / b)[:2]", "b[0] != 0 and b[1] != 0 and b[2] != 0", True),
    ("a[:2]", "(a * b / b)[:2]", "b[0] != 0 and b[1] != 0", False),
)

SHAPES = {"a": (3,), "b": (3,), "M": (2, 3), "N": (2, 3), "s": ()}
TYPES = "a: ax.Vector[3], b: ax.Vector[3], M: ax.Matrix[2, 3], N: ax.Matrix[2, 3], s: ax.Real"


def _pair(name, reference, implementation, guard=None):
    requires = "" if guard is None else ", requires=guard"
    source = f"""
def guard(a, b, M, N, s):
    return {guard}

@ax.spec
def reference({TYPES}):
    return {reference}

@ax.implements(reference{requires})
def implementation(a, b, M, N, s):
    return {implementation}
"""
    path = f"<axiom-shapes-{name}>"
    linecache.cache[path] = (len(source), None, source.splitlines(True), path)
    scope = {"ax": ax, "anp": anp}
    exec(compile(source, path, "exec"), scope)  # noqa: S102  Trusted test text.
    return scope["implementation"]


def _arguments():
    import numpy as np

    # Distinct entries, so a misplaced one is always seen.
    start, found = 1, []
    for shape in SHAPES.values():
        size = int(np.prod(shape))
        found.append(np.arange(start, start + size, dtype=float).reshape(shape)[()])
        start += size
    return found


class Definitions(unittest.TestCase):
    def test_tuples_match_numpy(self):
        # The definition itself, against NumPy's function of the same name.
        import numpy as np

        def tuples(x):
            return tuple(map(tuples, x)) if isinstance(x, list) else x

        arrays = dict(zip(SHAPES, _arguments(), strict=True))
        exact = {k: tuples(np.asarray(v).tolist()) for k, v in arrays.items()}
        for call in CALLS:
            if "[" in call or "@" in call:
                continue
            expected = eval(call, {"anp": np, **arrays})
            got = eval(call, {"anp": anp, **exact})
            np.testing.assert_array_equal(np.array(got), expected, call)
            np.testing.assert_array_equal(
                eval(call, {"anp": anp, **arrays}),
                expected,
                call,
            )

    def test_exact_reference_matches_numpy(self):
        for k, call in enumerate(CALLS):
            report = ax.check_numerics(_pair(f"exact{k}", call, call), *_arguments())
            self.assertEqual(report.status, "PASSED", (call, report))

    @unittest.skipUnless(find_spec("jax"), "requires JAX")
    def test_kernels_match_numpy(self):
        import numpy as np

        for k, call in enumerate(CALLS):
            f = _pair(f"jax{k}", call, call)
            kernel = ax.jit(f)
            valid, value = kernel.checked(*_arguments())
            self.assertTrue(bool(valid), call)
            np.testing.assert_allclose(
                np.asarray(value), f(*_arguments()), err_msg=call
            )


class Core(unittest.TestCase):
    def test_node(self):
        v, m = Var("v", Vector(2)), Var("m", Matrix(2, 2))
        node = Rearrange((v, m), ((0, 1), (1, 3), (1, 0)), (3,))
        self.assertEqual(node.sort, Vector(3))
        for args, entries, shape in (
            ((v,), ((0, 2),), (1,)),
            ((v,), ((1, 0),), (1,)),
            ((v,), ((0, -1),), (1,)),
            ((v,), ((0, 0),), (2,)),
            ((v,), ((0, 0),), ()),
        ):
            with self.assertRaises(ValueError):
                Rearrange(args, entries, shape)
        with self.assertRaises(TypeError):
            Rearrange((Var("x", Vector("n")),), ((0, 0),), (1,))

    def test_dropped_operands_keep_their_conditions(self):
        x = Var("x", REAL)
        from axiom.core import Binary, Constant

        node = Rearrange((x, Binary("div", x, x)), ((0, 0),), (1,))
        self.assertEqual(obligations(node), (Binary("ne", x, Constant(0)),))
        self.assertIs(Index(node, 0).sort, REAL)


class Rejections(unittest.TestCase):
    def test_source(self):
        for k, call in enumerate(
            (
                "anp.reshape(M, (4, 2))",
                "anp.reshape(M, (-1, 4))",
                "anp.reshape(M, (-1, -1))",
                "anp.reshape(M, (1, 2, 3))",
                "anp.reshape(M, s)",
                "anp.reshape(M)",
                "anp.concatenate((a, M))",
                "anp.concatenate((M, N), axis=2)",
                "anp.concatenate((s, s))",
                "anp.concatenate(a)",
                "anp.concatenate((a, b), out=a)",
                "anp.stack((a, M[0, :2]))",
                "anp.roll(a, s)",
                "anp.diff(a[:1])",
                "a[2:1]",
                "a[s:]",
                "a[1:, 0]",
                "M[5, 1:]",
            )
        ):
            report = ax.verify(_pair(f"bad{k}", call, call))
            self.assertEqual(report.status, "UNSUPPORTED", call)

    def test_symbolic_length(self):
        @ax.spec
        def reference(x: ax.Vector["n"]):  # noqa: F821
            return anp.sum(anp.flip(x))

        @ax.implements(reference)
        def implementation(x):
            return anp.sum(x)

        self.assertEqual(ax.verify(implementation).status, "UNSUPPORTED")


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Proofs(unittest.TestCase):
    def test_claims(self):
        from concurrent.futures import ThreadPoolExecutor

        def check(item):
            k, (reference, implementation, guard, _) = item
            return ax.verify(_pair(f"claim{k}", reference, implementation, guard))

        with ThreadPoolExecutor(4) as pool:
            reports = list(pool.map(check, enumerate(CLAIMS)))
        for claim, report in zip(CLAIMS, reports, strict=True):
            with self.subTest(claim[1]):
                proved = report.status == "PROVED"
                self.assertEqual(proved, claim[3], report.diagnostics[-1500:])
                self.assertIn(report.status, ("PROVED", "UNKNOWN", "REFUTED"))


if __name__ == "__main__":
    unittest.main()
