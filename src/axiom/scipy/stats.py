"""Distributions, as in ``scipy.stats``, usable in Axiom source programs.

Each distribution is a namespace of functions registered in ``axiom.ops``
under ``scipy.stats.<distribution>.<function>``, such as
``scipy.stats.norm.logpdf(x, loc=0, scale=1)``.
"""

__all__: list[str] = []
