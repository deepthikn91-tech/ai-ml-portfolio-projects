"""Documentation guard tests (Day 7, Week 1 cleanup).

Week 1's cleanup pass gave every public class, function and method in
the project's source modules a docstring. These tests pin that
standard so Week 2-4 code cannot quietly regress it: a new public
symbol without a docstring fails the suite, with the symbol named.

Scope is deliberate: only the source modules in the project root are
guarded (the test files document themselves through test names), and
only public names - privates (leading underscore, dunders included)
may rely on their enclosing class or module docstring.
"""

from __future__ import annotations

import ast
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE_MODULES = sorted(p for p in ROOT.glob("*.py") if not p.name.startswith("_"))


def _public_symbols(tree: ast.Module) -> list[ast.AST]:
    symbols: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                symbols.append(node)
    return symbols


class TestModuleDocstrings(unittest.TestCase):
    def test_every_source_module_has_a_docstring(self) -> None:
        self.assertTrue(SOURCE_MODULES, "no source modules found - wrong root?")
        for path in SOURCE_MODULES:
            with self.subTest(module=path.name):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                self.assertTrue(
                    ast.get_docstring(tree), f"{path.name} has no module docstring"
                )


class TestPublicSymbolDocstrings(unittest.TestCase):
    def test_every_public_symbol_has_a_docstring(self) -> None:
        missing: list[str] = []
        for path in SOURCE_MODULES:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in _public_symbols(tree):
                if not ast.get_docstring(node):  # type: ignore[arg-type]
                    missing.append(f"{path.name}:{node.lineno} {node.name}")
        self.assertEqual(missing, [], "public symbols missing docstrings: " + "; ".join(missing))

    def test_guard_actually_sees_symbols(self) -> None:
        # A guard that finds nothing proves nothing; the project is
        # known to define these public classes, so require them.
        names: set[str] = set()
        for path in SOURCE_MODULES:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            names.update(node.name for node in _public_symbols(tree))
        for expected in ("PopularityRecommender", "ContentBasedRecommender", "RunConfig"):
            self.assertIn(expected, names)


if __name__ == "__main__":
    unittest.main()
