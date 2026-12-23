"""sigmoid: the logistic function 1 / (1 + exp(-x)), total, scipy.special.expit.

NumPy has no logistic function, so arrays run the definition. Integer and
boolean inputs are promoted to float64 before the subtraction, as SciPy does,
so a uint8 input cannot wrap around; the exact expression stays
``1 / (1 + exp(0 - x))``. NumPy is imported lazily and only for this
promotion, so symbolic and exact evaluation work without it.
"""

from . import Composite, register_composite
from .exp import exp


def _float64(x):
    """Promote integer or boolean NumPy inputs to float64, pass anything else on."""
    try:
        import numpy as np
    except ImportError:  # Exact and symbolic paths do not need NumPy.
        return x
    if isinstance(x, np.ndarray | np.generic):
        return x.astype(np.float64) if x.dtype.kind in "biu" else x
    return x


sigmoid = register_composite(
    Composite(
        name="sigmoid", define=lambda x: 1 / (1 + exp(0 - _float64(x))), numpy=None
    )
)
