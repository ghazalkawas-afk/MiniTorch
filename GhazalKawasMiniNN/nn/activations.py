from .. import function as F
from ..tensor import Tensor
from .module import Module


class ReLU(Module):
    def forward(self, x):
        return F.ReLU().apply(x)


class Sigmoid(Module):
    def forward(self, x):
        return F.Sigmoid().apply(x)


class Tanh(Module):
    def forward(self, x):
        return F.Tanh().apply(x)


class Softmax(Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        e = (x - Tensor(x.data.max(axis=self.dim, keepdims=True))).exp()
        return e / e.sum(self.dim, keepdim=True)
