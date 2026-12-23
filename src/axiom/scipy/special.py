"""Special functions, as in ``scipy.special``, usable in Axiom source programs.

Each is a function registered in ``axiom.ops`` under ``scipy.special.<name>``,
or the ``axiom.numpy`` function of the same meaning.
"""

from ..numpy import sigmoid as expit

__all__ = [
    "expit",
]
