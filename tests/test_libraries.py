import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import axiom as ax
from axiom.lean import _lean_project, run_lean
from axiom.libraries import lake_executable
from examples.lean_binding import B, S, c, pipeline
from examples.project_out import orthogonal, orthonormal_rows, program

ROOT = Path(__file__).parents[1]
MODULE = "AxiomTestImports.TransformLaws"
SOURCE = ROOT / "examples/lean/AxiomExamples/TransformLaws.lean"


class LibraryDeclarations(unittest.TestCase):
    def test_only_names(self):
        library = ax.LeanLibrary(ROOT, [MODULE])
        for invalid in ("", "a.b\n#eval 1", "a b", ".Foo", "x; trivial", "../X", True):
            with self.subTest(name=invalid):
                with self.assertRaises(ValueError):
                    ax.LeanLibrary(ROOT, [invalid])
                with self.assertRaises(ValueError):
                    library.theorem(invalid)
        with self.assertRaises(TypeError):
            ax.primitive(ensures=ax.equal, proof="sorry")
        with self.assertRaises(ValueError):
            ax.verify(program, ensures=orthogonal, lemmas=["Foo"])
        with self.assertRaises(TypeError):
            ax.verify(pipeline(library), S, B, c, libraries=[library])

    def test_project_boundary(self):
        with TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                ax.LeanLibrary(temp, [MODULE])
            Path(temp, "lakefile.toml").touch()
            with self.assertRaisesRegex(ValueError, "one Lake project"):
                ax.verify(
                    program,
                    ensures=orthogonal,
                    libraries=[
                        ax.LeanLibrary(ROOT, [MODULE]),
                        ax.LeanLibrary(temp, [MODULE]),
                    ],
                )


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
class Bindings(unittest.TestCase):
    def setUp(self):
        self.project = _lean_project()
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "LEAN_PATH": str(self.folder)
                    + os.pathsep
                    + os.environ.get("LEAN_PATH", "")
                },
            )
        )
        self.library = ax.LeanLibrary(self.project, [MODULE])

    def compile_module(self, content):
        path = self.folder / "AxiomTestImports/TransformLaws.lean"
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)
        subprocess.run(
            [
                lake_executable(),
                "env",
                "lean",
                "-R",
                self.folder,
                "-o",
                path.with_suffix(".olean"),
                path,
            ],
            cwd=self.project,
            check=True,
            capture_output=True,
        )

    def test_proved_and_rebuilt(self):
        good = SOURCE.read_text()
        self.compile_module(good)
        fn = pipeline(self.library)
        with ax.Session() as session:
            result = session.verify(fn, S, B, c)
            self.assertEqual(result.status, "PROVED", result.diagnostics[:600])
            self.assertEqual(result.external_laws, ())
            self.assertEqual(result.dependencies, (("recover", "PROVED"),))
            self.assertIn("import " + MODULE, result.source)
            self.assertEqual(result.environment.theorems, ("TransformLaws.recover",))
            self.assertEqual(
                run_lean(result.source, "program", project=self.project).status,
                "PROVED",
            )
            # Keep the same theorem name and statement, replace its proof.
            self.compile_module(
                good.replace("rw [← Matrix.mul_assoc, h, Matrix.one_mul]", "sorry")
            )
            failed = session.verify(fn, S, B, c)
            self.assertEqual(failed.status, "UNKNOWN")
            self.assertIn("sorryAx", failed.diagnostics)
            self.assertNotEqual(result.environment.modules, failed.environment.modules)
            self.assertFalse(failed.reused)

    def test_wrong_theorem_and_missing_premise(self):
        self.compile_module(SOURCE.read_text())
        for fn in (
            pipeline(self.library, "TransformLaws.project_out"),
            pipeline(self.library, "TransformLaws.missing"),
        ):
            result = ax.verify(fn, S, B, c)
            self.assertEqual(result.status, "UNKNOWN", result.diagnostics[:600])
            self.assertEqual(result.steps[0].name, "recover")
        result = ax.verify(
            pipeline(self.library), S, B, c, requires=lambda S, B, c: ax.equal(c, c)
        )
        self.assertEqual(result.status, "UNKNOWN")
        self.assertEqual(result.steps[0].proof.status, "PROVED")

    def test_mixed_pipeline(self):
        self.compile_module(SOURCE.read_text())
        checked = pipeline(self.library)

        @ax.primitive(ensures=lambda x, r: ax.equal(r, x))
        def external(x):
            return x + x

        @ax.verified(
            requires=lambda S, B, c: ax.equal(S.T @ S, ax.identity(S.domain)),
            ensures=lambda S, B, c, r: ax.equal(r, S @ (B @ c)),
        )
        def mixed(S, B, c):
            return external(checked(S, B, c))

        result = ax.verify(mixed, S, B, c)
        self.assertEqual(result.status, "CONDITIONAL", result.diagnostics[:600])
        self.assertEqual([law.name for law in result.external_laws], ["external"])
        self.assertEqual(
            result.dependencies,
            (("recover", "PROVED"), ("reconstruct", "PROVED"), ("external", "ASSUMED")),
        )

    def test_unbuilt_import(self):
        with self.assertRaises(RuntimeError):
            ax.verify(program, ensures=orthogonal, libraries=[self.library])

    def test_package(self):
        self.compile_module(
            "import Mathlib.LinearAlgebra.Matrix.PosDef\n"
            "import Mathlib.Algebra.Order.Star.Real\nopen Matrix\n"
            "theorem TransformLaws.vanishes {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)\n"
            "    (h : Aᴴ * A = 0) : A = 0 := Matrix.conjTranspose_mul_self_eq_zero.mp h\n"
        )
        package = ax.Package("norms")

        @package.lemma(S, proof=self.library.theorem("TransformLaws.vanishes"))
        def vanishes(S):
            return ax.Lemma(
                requires=ax.equal(S.T @ S, ax.zero(S.domain, S.domain)),
                ensures=ax.equal(S, ax.zero(S.domain, S.codomain)),
            )

        self.assertEqual(package.verify()["vanishes"].status, "PROVED")

        def square_is_zero(S, B, c):
            A = S @ B
            return ax.equal(A.T @ A, ax.zero(B.domain, B.domain))

        def is_zero(S, B, c, result):
            return ax.equal(result, ax.zero(result.domain, result.codomain))

        def value(S, B, c):
            return S @ (B @ c)

        claim = {"requires": square_is_zero, "ensures": is_zero}
        for fn in (value, ax.verified(value)):
            self.assertEqual(ax.verify(fn, S, B, c, **claim).status, "UNKNOWN")
            report = ax.verify(fn, S, B, c, using=[package], **claim)
            self.assertEqual(report.status, "PROVED", report.diagnostics[:600])
            self.assertEqual(report.lemmas, ("norms.vanishes",))
            self.assertEqual(report.environment.imports, (MODULE,))

        # The lemma also proves the condition of a call, and a proposed fact.
        @ax.verified(
            requires=lambda A: ax.equal(A, ax.zero(A.domain, A.codomain)),
            ensures=lambda A, result: ax.equal(result, A),
        )
        def only_zero(A):
            return A

        @ax.verified(
            requires=lambda S: ax.equal(S.T @ S, ax.zero(S.domain, S.domain)),
            ensures=lambda S, result: ax.equal(result, S),
        )
        def caller(S):
            return only_zero(S)

        self.assertEqual(ax.verify(caller, S).status, "UNKNOWN")
        report = ax.verify(caller, S, using=[package])
        self.assertEqual(report.status, "PROVED", report.diagnostics[:600])

        # The named theorem has to prove the lemma, even an obvious one.
        obvious = ax.Package("obvious")
        proof = self.library.theorem("TransformLaws.vanishes")
        obvious.lemma(S, proof=proof)(lambda S: ax.Lemma(ensures=ax.equal(S, S)))
        (report,) = obvious.verify().values()
        self.assertEqual(report.status, "UNKNOWN")

    def test_hint_and_witness(self):
        self.compile_module(SOURCE.read_text())
        with patch.dict(
            os.environ, {"AXIOM_LEAN_PROJECT": str(self.folder / "invalid")}
        ):
            report = ax.verify(
                program,
                requires=orthonormal_rows,
                ensures=orthogonal,
                libraries=[self.library],
                lemmas=["TransformLaws.project_out"],
            )
        self.assertEqual(report.status, "PROVED", report.diagnostics[:600])
        self.assertEqual(report.environment.project, self.project)
        self.assertEqual(report.environment.imports, (MODULE,))
        self.assertIn("TransformLaws.project_out", report.source)
        replay = ax.Proof(report).check()
        self.assertEqual(replay.status, "PROVED", replay.diagnostics[:600])
        self.assertEqual(replay.environment, report.environment)
        missing = ax.verify(
            program,
            requires=orthonormal_rows,
            ensures=orthogonal,
            libraries=[self.library],
            lemmas=["TransformLaws.missing"],
        )
        self.assertEqual(missing.status, "UNKNOWN")
        result = ax.find_counterexample(
            program.property(orthogonal),
            dimensions={"Samples": 2, "Modes": 1},
            values=(1,),
            limit=1,
        )
        self.assertEqual(result.status, "REFUTED", result.diagnostics[:600])
