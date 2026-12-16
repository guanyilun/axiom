"""Standalone package checks usable without the tools or examples."""

import os
import unittest
from importlib.metadata import version
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from unittest.mock import patch

import axiom as ax


@ax.spec
def objective(x: ax.Real):
    return (x - 1) ** 2


@ax.implements(objective)
def expanded(x):
    return x * x - 2 * x + 1


class Library(unittest.TestCase):
    def test_exports(self):
        self.assertEqual(ax.__version__, version("axiom-prototype"))
        for name in ax.__all__:
            self.assertTrue(hasattr(ax, name), name)
        self.assertEqual(expanded(1.5), objective(1.5))

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_numerics(self):
        r = ax.check_numerics(expanded, 1.5)
        self.assertIsInstance(r, ax.NumericalReport)
        self.assertEqual(r.status, "PASSED")

    @unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
    def test_proof(self):
        r = ax.verify(expanded)
        self.assertIsInstance(r, ax.Report)
        self.assertEqual(r.status, "PROVED", r.diagnostics)

    def test_invalid_project(self):
        with (
            TemporaryDirectory() as folder,
            patch.dict(os.environ, {"AXIOM_LEAN_PROJECT": folder}),
            self.assertRaisesRegex(RuntimeError, "AXIOM_LEAN_PROJECT"),
        ):
            ax.verify(expanded)
