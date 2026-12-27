"""Check which modules may import which, and run the examples in docs/core.md."""

import ast
import doctest
import sys
import unittest
from pathlib import Path
from types import ModuleType

import axiom

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/axiom"

# Layers from the bottom up. A module imports its own layer and lower ones.
# Frontends and backends stand side by side: neither imports the other.
# A name also covers the modules inside it, unless they are named themselves.
LAYERS = {
    "core": ("core",),
    "language": (
        "array_ops",
        "claims",
        "contracts",
        "exact",
        "helpers",
        "hints",
        "indexing",
        "interpret",
        "ops",
        "program",
        "recording",
        "reductions",
        "series",
        "shapes",
        "transforms",
    ),
    "frontends": ("capture", "frontends"),
    "backends": (
        "backends",
        "lean",
        "lemmas",
        "libraries",
        "numerical",
        "operator_algebra",
        "packages",
    ),
    "verification": (
        "artifacts",
        "composition",
        "equivalence",
        "modular",
        "operator_calls",
        "operator_source",
        "real_proofs",
        "source_contracts",
        "verification",
    ),
    "tools": ("tools",),
    "public names": ("", "lax", "nn", "numpy", "scipy"),
}
BELOW = {
    "core": set(),
    "language": {"core"},
    "frontends": {"core", "language"},
    "backends": {"core", "language"},
    "verification": {"core", "language", "frontends", "backends"},
    "tools": {"core", "language", "frontends", "backends", "verification"},
    "public names": set(LAYERS),
}
# Imports against the layers, each inside a function, and why they are kept.
EXCEPTIONS = {
    ("capture", "backends.jax_program"): "Program.to_jax()",
    ("capture", "lean"): "Program.to_lean()",
    ("contracts", "lean"): "Contract.lean()",
    ("frontends.python", ""): "recognizes the decorator @ax.jit",
    ("ops", "backends.exact"): "a function called on exact numbers",
    ("ops.fourier", "backends.exact"): "a function called on exact numbers",
    ("ops.fourier", "frontends.tracing"): "a function called on exact numbers",
    ("ops", "frontends.tracing"): "a function called on exact numbers",
    ("reductions", "backends.exact"): "a function called on exact numbers",
}


def modules() -> dict[str, Path]:
    """Every module by its name inside the package, which itself is ''."""
    found = {}
    for path in PACKAGE.rglob("*.py"):
        parts = path.relative_to(PACKAGE).with_suffix("").parts
        found[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return found


def layer(module: str) -> str:
    """The layer that names the module or the nearest package around it."""
    named = {name: key for key, names in LAYERS.items() for name in names}
    outer = module
    while outer not in named and "." in outer:
        outer = outer.rpartition(".")[0]
    if outer not in named:
        raise AssertionError(f"add axiom.{module} to a layer in {__file__}")
    return named[outer]


def imports(module: str, found: dict[str, Path]):
    """The modules it imports, and whether each import runs with the module."""
    path = found[module]
    package = module.split(".") if module else []
    if path.name != "__init__.py":
        package.pop()
    tree = ast.parse(path.read_text())
    inner = {
        id(node)
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
        for node in ast.walk(function)
    }
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.ImportFrom):
            base = node.module.split(".") if node.module else []
            if node.level:
                base = package[: len(package) - node.level + 1] + base
            elif base[0] == "axiom":
                base = base[1:]
            else:
                continue
            for alias in node.names:
                name = ".".join([*base, alias.name])
                names.append(name if name in found else ".".join(base))
        elif isinstance(node, ast.Import):
            names = [
                alias.name.partition(".")[2]
                for alias in node.names
                if alias.name.split(".")[0] == "axiom"
            ]
        for name in names:
            yield name, id(node) not in inner


class Architecture(unittest.TestCase):
    def test_layers(self):
        found = modules()
        used = set()
        for module in found:
            here = layer(module)
            for target, at_start in imports(module, found):
                there = layer(target)
                if there == here or there in BELOW[here]:
                    continue
                self.assertIn(
                    (module, target),
                    EXCEPTIONS,
                    f"axiom.{module} ({here}) imports axiom.{target} ({there})",
                )
                self.assertFalse(at_start, (module, target))
                used.add((module, target))
        self.assertEqual(used, set(EXCEPTIONS), "remove exceptions no longer needed")

    def test_layers_name_existing_modules(self):
        names = [name for names in LAYERS.values() for name in names]
        self.assertEqual(len(names), len(set(names)))
        self.assertLessEqual(set(names), set(modules()))

    def test_public_names_are_not_modules(self):
        # Importing a module axiom.x replaces an attribute x of the package.
        for name in axiom.__all__:
            self.assertNotIsInstance(getattr(axiom, name), ModuleType, name)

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
