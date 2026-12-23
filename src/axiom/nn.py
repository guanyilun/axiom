"""Neural-network functions, as in ``jax.nn``, usable in Axiom source programs.

Each is a function registered in ``axiom.ops`` under ``nn.<name>``, or the
``axiom.numpy`` function of the same meaning.
"""

from .numpy import sigmoid, softplus

__all__ = [
    "sigmoid",
    "softplus",
]
