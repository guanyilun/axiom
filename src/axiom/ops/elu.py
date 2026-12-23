"""JAX's exponential linear unit, with default alpha one."""

from . import Composite, register_composite
from .exp import exp
from .maximum import maximum
from .minimum import minimum

elu = register_composite(
    Composite(
        name="nn.elu",
        define=lambda x, alpha: maximum(x, 0) + alpha * (exp(minimum(x, 0)) - 1),
        numpy=None,
        arity=2,
        defaults=(1,),
    )
)
