"""A warm proof must not bypass a changed Lean project."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import axiom as ax
from axiom.lean import run_lean


@ax.spec
def identity(x: ax.Real):
    return x


@ax.implements(identity)
def same(x):
    return x


class SessionContext(unittest.TestCase):
    def test_recheck_on_project_or_pin_change(self):
        session = ax.Session()
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ),
            patch(
                "axiom.real_proofs.run_lean", return_value=ax.Report("PROVED", "", "")
            ) as lean,
        ):
            for name in ("one", "two"):
                root = Path(tmp, name)
                root.mkdir()
                (root / "lakefile.toml").touch()
                os.environ["AXIOM_LEAN_PROJECT"] = str(root)
                self.assertFalse(session.verify(same).reused)
                self.assertTrue(session.verify(same).reused)
                for pin in ("lean-toolchain", "lake-manifest.json", "lakefile.toml"):
                    (root / pin).write_text("changed")
                    self.assertFalse(session.verify(same).reused)
            self.assertEqual(lean.call_count, 8)
            self.assertTrue(session.verify(same).reused)
            lean.side_effect = run_lean
            os.environ["AXIOM_LEAN_PROJECT"] = tmp
            with self.assertRaisesRegex(RuntimeError, "No Lake project"):
                session.verify(same)
