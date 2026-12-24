"""The neural-network log1mexp primitive, defined for positive inputs."""

from . import Composite, register_composite
from .exp import exp
from .log import log

log1mexp = register_composite(
    Composite(name="nn.log1mexp", define=lambda x: log(1 - exp(0 - x)), numpy=None)
)
