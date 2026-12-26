"""Run every COUNT-th test, so that several machines can share the suite.

python tests/run_part.py PART COUNT, with PART from 1 to COUNT.
"""

import sys
import unittest
from pathlib import Path


def tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from tests(item)
        else:
            yield item


if __name__ == "__main__":
    part, count = map(int, sys.argv[1:])
    if not 1 <= part <= count:
        sys.exit("PART goes from 1 to COUNT")
    root = Path(__file__).parents[1]
    sys.path.insert(0, str(root))  # For the examples.
    found = list(tests(unittest.defaultTestLoader.discover(str(root / "tests"))))
    chosen = unittest.TestSuite(found[part - 1 :: count])
    print(f"Part {part} of {count}: {chosen.countTestCases()} of {len(found)} tests")
    result = unittest.TextTestRunner().run(chosen)
    sys.exit(not result.wasSuccessful())
