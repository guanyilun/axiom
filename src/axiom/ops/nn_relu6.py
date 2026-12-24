"""The ReLU6 activation, clipping the rectified value at six."""

from . import Composite, register_composite
from .minimum import minimum
from .nn_relu import relu

relu6 = register_composite(
    Composite(name="nn.relu6", define=lambda x: minimum(relu(x), 6), numpy=None)
)
