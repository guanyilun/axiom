"""Leaky rectified linear activation."""

from . import Composite, register_composite
from .maximum import maximum

leaky_relu = register_composite(
    Composite(
        name="nn.leaky_relu",
        define=lambda x, negative_slope: (
            maximum(x, 0) - negative_slope * maximum(0 - x, 0)
        ),
        numpy=None,
        arity=2,
        defaults=(0.01,),
    )
)
