"""Selection by a condition: where(c, a, b) is a if c holds, otherwise b.

As in NumPy, both branches are evaluated, so both must be defined.
"""

from ..core import BOOL, REAL
from . import Elementwise, register

where = register(
    Elementwise(
        name="where",
        lean="if",
        imports=(),
        lemmas=(),
        domain=lambda c, a, b: None,
        domain_text=lambda c, a, b: None,
        exact=lambda c, a, b: a if c else b,
        defined=lambda c, a, b: True,
        complex=True,
        numpy="where",
        jax="where",
        params=(BOOL, REAL, REAL),
        render=lambda c, a, b: f"(if {c} then {a} else {b})",
        tactic="(split_ifs <;> first | rfl | ring1 | linarith | nlinarith)",
    )
)
