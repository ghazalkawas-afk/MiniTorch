import numpy as np
from .. import function as F
from ..tensor import Tensor
from .module import Module, Parameter


def _uniform(shape, fan_in):
    bound = 1 / np.sqrt(fan_in)
    return Parameter(np.random.uniform(-bound, bound, shape))


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = _uniform((out_features, in_features), in_features)
        self.bias = _uniform((out_features,), in_features) if bias else None

    def forward(self, x):
        out = x @ self.weight.transpose(0, 1)
        return out if self.bias is None else out + self.bias


def _windows(x, k, stride):
    """(N,C,H,W) -> (N,C,H_out,W_out,k,k)"""
    h = (x.shape[2] - k) // stride + 1
    w = (x.shape[3] - k) // stride + 1
    rows = stride * np.arange(h)[:, None] + np.arange(k)
    cols = stride * np.arange(w)[:, None] + np.arange(k)
    return x[:, :, rows[:, None, :, None], cols[None, :, None, :]]


class Conv2d(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        fan_in = in_channels * kernel_size ** 2
        self.weight = _uniform((out_channels, in_channels, kernel_size, kernel_size), fan_in)
        self.bias = _uniform((out_channels,), fan_in)
        self.k, self.stride, self.padding = kernel_size, stride, padding

    def forward(self, x):
        n, c, height, width = x.shape
        p = self.padding
        if p:
            inside = (slice(None), slice(None), slice(p, p + height), slice(p, p + width))
            x = F.Scatter(inside, (n, c, height + 2 * p, width + 2 * p)).apply(x)
        win = _windows(x, self.k, self.stride)
        h, w = win.shape[2], win.shape[3]
        out_channels = self.weight.shape[0]
        columns = win.transpose(1, 2).transpose(2, 3).reshape(n, h * w, c * self.k ** 2)
        out = columns @ self.weight.reshape(out_channels, -1).transpose(0, 1)
        out = out.transpose(1, 2).reshape(n, out_channels, h, w)
        return out + self.bias.reshape(1, out_channels, 1, 1)


class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None):
        super().__init__()
        self.k, self.stride = kernel_size, stride or kernel_size

    def forward(self, x):
        win = _windows(x, self.k, self.stride)
        flat = win.reshape(*win.shape[:4], self.k ** 2)
        best = flat.data.argmax(axis=-1)
        return flat[(*np.indices(best.shape), best)]


class BatchNorm2d(Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.weight = Parameter(np.ones(num_features))
        self.bias = Parameter(np.zeros(num_features))
        self.eps, self.momentum = eps, momentum
        self.running_mean = np.zeros((1, num_features, 1, 1))
        self.running_var = np.ones((1, num_features, 1, 1))

    def forward(self, x):
        if self.training:
            mean = x.mean((0, 2, 3), keepdim=True)
            var = ((x - mean) ** 2).mean((0, 2, 3), keepdim=True)
            count = x.data.size / x.shape[1]
            m = self.momentum
            self.running_mean = (1 - m) * self.running_mean + m * mean.data
            self.running_var = (1 - m) * self.running_var + m * var.data * count / max(count - 1, 1)
        else:
            mean, var = Tensor(self.running_mean), Tensor(self.running_var)
        out = (x - mean) / (var + self.eps) ** 0.5
        return out * self.weight.reshape(1, -1, 1, 1) + self.bias.reshape(1, -1, 1, 1)
