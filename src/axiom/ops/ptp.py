"""The range of an array: its largest entry minus its smallest."""

from ..reductions import REDUCTIONS
from . import Composite, register_composite

ptp = register_composite(
    Composite(
        name="ptp",
        define=lambda x, axis=None: (
            REDUCTIONS["max"](x, axis) - REDUCTIONS["min"](x, axis)
        ),
        numpy="ptp",
        options=("axis",),
    )
)
