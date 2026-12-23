"""Neural-network functions, as in ``jax.nn``, usable in Axiom source programs.

Every function registered in ``axiom.ops`` under ``nn.<name>``, with the
``axiom.numpy`` functions of the same meaning.
"""

from .numpy import sigmoid, softplus
from .ops import exports as _exports

globals().update(_exports("nn"))

__all__ = ["sigmoid", "softplus", *sorted(_exports("nn"))]  # noqa: PLE0604  Names from the registry.
