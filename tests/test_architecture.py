"""Check the core's import boundary and run the examples in docs/core.md."""

import ast
import doctest
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/axiom"


class Architecture(unittest.TestCase):
    def test_core_dependencies(self):
        allowed = {
            "types": set(),
            "elementwise": set(),
            "expressions": {"elementwise", "types"},
            "traversal": {"expressions", "types"},
            "predicates": {"expressions", "types"},
            "operators": {"expressions", "predicates", "types"},
            "arrays": {"expressions", "types"},
            "loops": {"arrays", "expressions", "types"},
            "bindings": {"arrays", "expressions", "loops", "traversal", "types"},
            "obligations": {
                "arrays",
                "bindings",
                "elementwise",
                "expressions",
                "loops",
                "traversal",
                "types",
            },
        }
        allowed["__init__"] = set(allowed)
        paths = list((PACKAGE / "core").glob("*.py"))
        self.assertEqual({p.stem for p in paths}, set(allowed))
        for path in paths:
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.level:
                    self.assertEqual(node.level, 1, path)
                    self.assertIn(node.module, allowed[path.stem], path)
                elif isinstance(node, ast.ImportFrom):
                    self.assertIn(
                        node.module.split(".")[0], sys.stdlib_module_names, path
                    )
                elif isinstance(node, ast.Import):
                    for name in node.names:
                        self.assertIn(
                            name.name.split(".")[0], sys.stdlib_module_names, path
                        )

    def test_examples(self):
        result = doctest.testfile(str(ROOT / "docs/core.md"), module_relative=False)
        self.assertGreaterEqual(result.attempted, 12)
        self.assertEqual(result.failed, 0)
