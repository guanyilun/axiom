"""Distributions, as in ``scipy.stats``, usable in Axiom source programs.

Every function registered in ``axiom.ops`` under
``scipy.stats.<distribution>.<function>``, gathered per distribution, such as
``scipy.stats.norm.logpdf(x, loc=0, scale=1)``.
"""

from ..ops import exports as _exports

globals().update(_exports("scipy.stats"))

__all__ = [*sorted(_exports("scipy.stats"))]  # noqa: PLE0604  Names from the registry.
