"""Functions of ``jax.lax``, usable in Axiom source programs.

Every function registered in ``axiom.ops`` under ``lax.<name>``, and the
``axiom.numpy`` functions ``jax.lax`` names differently (lax.max is maximum),
with the control flow of ``jax.lax``.
"""

from .frontends.loops import fori_loop, scan, while_loop
from .frontends.tracing import cond
from .ops import exports as _exports

globals().update(_exports("lax"))

__all__ = ["cond", "fori_loop", "scan", "while_loop", *sorted(_exports("lax"))]  # noqa: PLE0604  Names from the registry.
