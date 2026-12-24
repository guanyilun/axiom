"""Independent claims about mathematical specifications."""

import inspect
from collections.abc import Callable
from dataclasses import dataclass, replace


@dataclass(frozen=True, kw_only=True)
class Theorem:
    """A claim awaiting verification. The predicate takes inputs, result, then scalars."""

    spec: Callable
    ensures: Callable
    requires: Callable | None = None
    implementation: Callable | None = None

    def __post_init__(self):
        if not getattr(self.spec, "__axiom_spec__", False):
            raise TypeError("theorem needs an @ax.spec reference")
        if not inspect.isfunction(self.ensures) or (
            self.requires is not None and not inspect.isfunction(self.requires)
        ):
            raise TypeError("theorem predicates must be functions")
        if self.implementation is not None and (
            getattr(self.implementation, "__axiom_impl__", None) is not self.spec
        ):
            raise TypeError("implementation must implement the theorem's specification")

    def on(self, implementation):
        """Require a proof of refinement as well as the mathematical claim."""
        if implementation is None:
            raise TypeError("expected an @ax.implements function")
        return replace(self, implementation=implementation)
