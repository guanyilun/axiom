"""Check the documentation: its links, its lists of names and its examples.

The examples need Lean and JAX. A block that cannot run here has a comment
``<!-- not run: reason -->`` above it.
"""

import importlib
import os
import re
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import axiom as ax
from axiom.lean import _lean_project
from axiom.libraries import lake_executable

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / f"{name}.md" for name in ("README", "LIBRARY", "EXAMPLES", "AGENTS")]
PAGES += sorted((ROOT / "docs").glob("*.md"))
STATUS = "PROVED|UNKNOWN|REFUTED|UNSUPPORTED|CONDITIONAL|PASSED|FAILED"

# Runs the blocks of one page in order, each from a file of its own, since
# Axiom reads the source of functions from their files.
RUNNER = """
import sys
from pathlib import Path
names = {"__name__": "__main__"}
for path in sorted(Path("blocks").glob("*.py")):
    exec(compile(path.read_text(), str(path.resolve()), "exec"), names)
"""


def parts(text: str):
    """The text outside code blocks, and each block's language, code and
    whether it can run."""
    prose, blocks = [], []
    pattern = r"^((?:<!-- not run: .*? -->\n)?)```(\w*)\n(.*?)^```$"
    end = 0
    for match in re.finditer(pattern, text, re.MULTILINE | re.DOTALL):
        prose.append(text[end : match.start()])
        blocks.append((match[2], match[3], not match[1]))
        end = match.end()
    return "".join([*prose, text[end:]]), blocks


def anchors(path: Path) -> set[str]:
    """GitHub's anchors of a page's headings."""
    headings = re.findall(r"^#+ (.*)$", parts(path.read_text("utf-8"))[0], re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


class Documentation(unittest.TestCase):
    def test_links(self):
        for page in PAGES:
            prose, _ = parts(page.read_text("utf-8"))
            for link in re.findall(r"\]\(([^)\s]+)\)", prose):
                if link.startswith("https://"):
                    continue
                file, _, anchor = link.partition("#")
                target = page.parent / file if file else page
                with self.subTest(page=page.name, link=link):
                    self.assertTrue(target.exists())
                    if anchor:
                        self.assertIn(anchor, anchors(target))

    def test_every_page_is_in_the_index(self):
        index = (ROOT / "docs/index.md").read_text("utf-8")
        for page in (ROOT / "docs").glob("*.md"):
            if page.name != "index.md":
                self.assertIn(f"({page.name}", index)

    def test_public_names(self):
        text = (ROOT / "LIBRARY.md").read_text("utf-8")
        table = text.split("## Public API")[1].split("\n## ")[0]
        self.assertEqual(set(ax.__all__) - set(re.findall(r"`(\w+)`", table)), set())

    def test_functions(self):
        text = (ROOT / "docs/functions.md").read_text("utf-8")
        listed = set(re.findall(r"(?:`|anp\.|nn\.|special\.)(\w+)(?=[`(])", text))
        known = set()
        for module in ("numpy", "nn", "lax", "scipy.special", "scipy.stats"):
            found = importlib.import_module(f"axiom.{module}")
            known |= set(found.__all__)
        self.assertEqual(known - listed, set(), "missing from docs/functions.md")
        other = {
            "axiom",
            "fft",
            "ifft",
            "rfft",
            "irfft",
            "fft2",
            "float32",
            "k",
            "norm",
            "w",
            "inv",
            "logpdf",
            "pdf",
            "requires",
            "n",
            "y",
            "axis",
            "set",
            "solve",
            "x",
            "a",
            "b",
        }
        self.assertEqual(listed - known - other, set(), "not a function")

    def test_examples_compile(self):
        for page in PAGES:
            for language, code, _ in parts(page.read_text("utf-8"))[1]:
                if language == "python":
                    with self.subTest(page=page.name):
                        compile(code, page.name, "exec")


@unittest.skipUnless(os.getenv("AXIOM_LEAN"), "requires Lean")
@unittest.skipUnless(find_spec("jax"), "requires JAX")
class Examples(unittest.TestCase):
    """One test per page with examples, added below."""

    def build_example_module(self, folder: Path):
        """Compile the Lean module of the pages about Lean libraries."""
        source = ROOT / "examples/lean/AxiomExamples/TransformLaws.lean"
        output = folder / "AxiomExamples/TransformLaws.olean"
        output.parent.mkdir(parents=True)
        subprocess.run(
            [lake_executable(), "env", "lean", "-R", source.parents[1]]
            + ["-o", output, source],
            cwd=_lean_project(),
            check=True,
            capture_output=True,
        )

    def run_page(self, page: Path):
        blocks = parts(page.read_text("utf-8"))[1]
        code = [
            text for language, text, runs in blocks if language == "python" and runs
        ]
        with TemporaryDirectory() as folder:
            home = Path(folder)
            (home / "blocks").mkdir()
            (home / "examples").symlink_to(ROOT / "examples")
            for k, text in enumerate(code):
                (home / f"blocks/{k:03}.py").write_text(text, "utf-8")
            if any("TransformLaws" in text for text in code):
                self.build_example_module(home / "modules")
            lean_path = [str(home / "modules"), os.getenv("LEAN_PATH", "")]
            result = subprocess.run(
                [sys.executable, "-c", RUNNER],
                cwd=home,
                env={
                    "ELAN_HOME": str(Path.home() / ".elan"),
                    "AXIOM_LEAN_PROJECT": str(ROOT),
                    **os.environ,
                    "HOME": folder,
                    "LEAN_PATH": os.pathsep.join(filter(None, lean_path)),
                    "JAX_ENABLE_X64": "1",
                    "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), folder]),
                },
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # The statuses that comments promise are printed, in this order.
        promised = re.findall(rf"print\(.*\) +# ({STATUS})\b", "\n".join(code))
        printed = iter(re.findall(rf"\b(?:{STATUS})\b", result.stdout))
        for status in promised:
            self.assertIn(status, printed, result.stdout)


def _add(page: Path):
    def test(self):
        self.run_page(page)

    setattr(Examples, f"test_{page.stem.lower().replace('-', '_')}", test)


for _page in PAGES:
    if any(
        language == "python" and runs
        for language, _, runs in parts(_page.read_text("utf-8"))[1]
    ):
        _add(_page)


if __name__ == "__main__":
    unittest.main()
