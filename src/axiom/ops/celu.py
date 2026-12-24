"""JAX's continuously differentiable exponential linear unit."""

from . import Composite, register_composite
from .exp import exp
from .maximum import maximum
from .minimum import minimum

celu = register_composite(
    Composite(
        name="nn.celu",
        define=lambda x, alpha: (
            maximum(x, 0) + alpha * (exp(minimum(x, 0) / alpha) - 1)
        ),
        numpy=None,
        arity=2,
        defaults=(1,),
    )
)
