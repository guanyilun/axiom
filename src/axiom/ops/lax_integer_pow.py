"""Integer powers exposed by ``jax.lax.integer_pow``."""

from . import Composite, register_composite

integer_pow = register_composite(
    Composite(
        name="lax.integer_pow",
        define=lambda x, n: x**n if n >= 0 else 1 / x ** (-n),
        arity=2,
        static=(1,),
    )
)
