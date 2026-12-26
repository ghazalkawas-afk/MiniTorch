import weakref
import numpy as np
from . import tensor as T

_grad_enabled = True


class set_grad:
    def __init__(self, mode):
        self.mode = mode

    def __enter__(self):
        global _grad_enabled
        self.previous, _grad_enabled = _grad_enabled, self.mode

    def __exit__(self, *args):
        global _grad_enabled
        _grad_enabled = self.previous


class no_grad(set_grad):
    def __init__(self):
        super().__init__(False)


class Function:
    """forward على NumPy، و backward على Tensors (مشان create_graph)"""

    def apply(self, *inputs):
        inputs = tuple(T._as_tensor(x) for x in inputs)
        data = self.forward(*[x.data for x in inputs])
        requires = _grad_enabled and any(x.requires_grad for x in inputs)
        out = T.Tensor(data, requires_grad=requires)
        if requires:
            out.creator = self                # مرجع قوي
            self.inputs = inputs
            self.output = weakref.ref(out)    # مرجع ضعيف لمنع الدائرة
        return out

    def forward(self, *arrays):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError


def unbroadcast(grad, shape):
    if grad.shape == shape:
        return grad
    extra = grad.data.ndim - len(shape)
    axes = tuple(range(extra)) + tuple(
        i + extra for i, s in enumerate(shape) if s == 1
    )
    return grad.sum(axes, keepdim=True).reshape(shape)


class Add(Function):
    def forward(self, a, b):
        return a + b

    def backward(self, grad):
        return grad, grad


class Mul(Function):
    def forward(self, a, b):
        return a * b

    def backward(self, grad):
        a, b = self.inputs
        return grad * b, grad * a


class Pow(Function):
    def __init__(self, p):
        self.p = p  # رقم عادي فقط

    def forward(self, a):
        return a ** self.p

    def backward(self, grad):
        a, = self.inputs
        if self.p == 0:
            return (grad * 0,)
        return (grad * self.p * a ** (self.p - 1),)


class MatMul(Function):
    def forward(self, a, b):
        if a.ndim < 2 or b.ndim < 2:
            raise ValueError("matmul needs at least 2D inputs")
        return a @ b

    def backward(self, grad):
        a, b = self.inputs
        return grad @ b.transpose(-1, -2), a.transpose(-1, -2) @ grad


class Sum(Function):
    def __init__(self, dim, keepdim):
        self.dim, self.keepdim = dim, keepdim

    def forward(self, a):
        return a.sum(axis=self.dim, keepdims=self.keepdim)

    def backward(self, grad):
        a, = self.inputs
        kept = np.sum(a.data, axis=self.dim, keepdims=True).shape
        return (Expand(a.shape).apply(grad.reshape(kept)),)


class Expand(Function):
    def __init__(self, shape):
        self.shape = shape

    def forward(self, a):
        return np.broadcast_to(a, self.shape).copy()

    def backward(self, grad):
        return (grad,)  # unbroadcast بيعمل الباقي


class Reshape(Function):
    def __init__(self, shape):
        self.shape = shape

    def forward(self, a):
        return a.reshape(self.shape)

    def backward(self, grad):
        return (grad.reshape(self.inputs[0].shape),)


class Transpose(Function):
    def __init__(self, dim0, dim1):
        self.dims = dim0, dim1

    def forward(self, a):
        return np.swapaxes(a, *self.dims)

    def backward(self, grad):
        return (grad.transpose(*self.dims),)


class Exp(Function):
    def forward(self, a):
        return np.exp(a)

    def backward(self, grad):
        return (grad * self.output(),)


class Log(Function):
    def forward(self, a):
        return np.log(a)

    def backward(self, grad):
        return (grad / self.inputs[0],)


class GetItem(Function):
    def __init__(self, index):
        self.index = index

    def forward(self, a):
        return np.array(a[self.index])

    def backward(self, grad):
        return (Scatter(self.index, self.inputs[0].shape).apply(grad),)


class Scatter(Function):
    """عكس GetItem: بتحط القيم بأماكنها ضمن مصفوفة أصفار"""

    def __init__(self, index, shape):
        self.index, self.shape = index, shape

    def forward(self, a):
        out = np.zeros(self.shape)
        np.add.at(out, self.index, a)  # بتراكم المؤشرات المكررة
        return out

    def backward(self, grad):
        return (grad[self.index],)


class ReLU(Function):
    def forward(self, a):
        return np.maximum(a, 0)

    def backward(self, grad):
        return (grad * (self.inputs[0].data > 0),)


class Sigmoid(Function):
    def forward(self, a):
        return 1 / (1 + np.exp(-a))

    def backward(self, grad):
        out = self.output()
        return (grad * out * (1 - out),)


class Tanh(Function):
    def forward(self, a):
        return np.tanh(a)

    def backward(self, grad):
        out = self.output()
        return (grad * (1 - out * out),)
