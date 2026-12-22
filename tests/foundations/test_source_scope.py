"""A later assignment shadows an external name for the entire Python function."""

import unittest

import axiom as ax
from axiom import sum  # intentional global collision with ax.sum


@ax.spec
def total(v: ax.Vector[2]):
    return ax.sum(v)


@ax.implements(total)
def shadowed(v):
    first = ax.sum(v)
    second = sum(v)  # noqa: F823 -- intentionally read before assignment
    sum = first  # noqa: F841 -- establish local scope
    return second


class SourceScope(unittest.TestCase):
    def test_unbound_local_never_resolves_to_global(self):
        with self.assertRaises(UnboundLocalError):
            shadowed([1, 2])
        report = ax.verify(shadowed)
        self.assertEqual(report.status, "UNSUPPORTED")
        self.assertIn("unbound local", report.diagnostics)
