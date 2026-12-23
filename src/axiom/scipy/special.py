"""Special functions, as in ``scipy.special``, usable in Axiom source programs.

Every function registered in ``axiom.ops`` under ``scipy.special.<name>``, with
the ``axiom.numpy`` functions of the same meaning.
"""

from ..numpy import sigmoid as expit
from ..ops import exports as _exports

globals().update(_exports("scipy.special"))

__all__ = ["expit", *sorted(_exports("scipy.special"))]  # noqa: PLE0604  Names from the registry.
