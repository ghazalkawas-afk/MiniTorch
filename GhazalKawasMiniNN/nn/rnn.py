import numpy as np
from ..tensor import Tensor
from .module import Module
from .layers import Linear
from .activations import Sigmoid, Tanh


class RNNCell(Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.ih = Linear(input_size, hidden_size)
        self.hh = Linear(hidden_size, hidden_size)
        self.hidden_size = hidden_size

    def forward(self, x, h=None):
        if h is None:
            h = Tensor(np.zeros((x.shape[0], self.hidden_size)))
        return Tanh()(self.ih(x) + self.hh(h))


class LSTMCell(Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.ih = Linear(input_size, 4 * hidden_size)
        self.hh = Linear(hidden_size, 4 * hidden_size)
        self.hidden_size = hidden_size

    def forward(self, x, state=None):
        n = self.hidden_size
        if state is None:
            zeros = Tensor(np.zeros((x.shape[0], n)))
            state = zeros, zeros
        h, c = state
        gates = self.ih(x) + self.hh(h)
        i, f, g, o = (gates[:, k * n:(k + 1) * n] for k in range(4))
        c = Sigmoid()(f) * c + Sigmoid()(i) * Tanh()(g)
        h = Sigmoid()(o) * Tanh()(c)
        return h, c
