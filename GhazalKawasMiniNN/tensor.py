import numpy as np
from . import function as F


class Tensor:
    __array_ufunc__ = None  # حتى يشتغل ndarray * Tensor

    def __init__(self, data, requires_grad=False):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None      # Tensor متل PyTorch
        self.creator = None

    @property
    def shape(self):
        return self.data.shape

    @property
    def is_leaf(self):
        return self.creator is None

    def __add__(self, other):
        return F.Add().apply(self, other)

    def __sub__(self, other):
        return F.Add().apply(self, -_as_tensor(other))

    def __rsub__(self, other):
        return F.Add().apply(other, -self)

    def __mul__(self, other):
        return F.Mul().apply(self, other)

    def __truediv__(self, other):
        return self * _as_tensor(other) ** -1

    def __rtruediv__(self, other):
        return self ** -1 * other

    def __neg__(self):
        return F.Mul().apply(self, -1.0)

    def __pow__(self, p):
        return F.Pow(p).apply(self)

    def __matmul__(self, other):
        return F.MatMul().apply(self, other)

    __radd__ = __add__
    __rmul__ = __mul__

    def sum(self, dim=None, keepdim=False):
        return F.Sum(dim, keepdim).apply(self)

    def mean(self, dim=None, keepdim=False):
        out = self.sum(dim, keepdim)
        return out * (out.data.size / self.data.size)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        return F.Reshape(shape).apply(self)

    def transpose(self, dim0, dim1):
        return F.Transpose(dim0, dim1).apply(self)

    def __getitem__(self, index):
        return F.GetItem(index).apply(self)

    def exp(self):
        return F.Exp().apply(self)

    def log(self):
        return F.Log().apply(self)

    def backward(self, gradient=None, retain_graph=False, create_graph=False):
        if not self.requires_grad:
            raise RuntimeError("this tensor does not require grad")
        if gradient is None:
            if self.data.size != 1:
                raise RuntimeError("gradient is required for non-scalar outputs")
            gradient = np.ones_like(self.data)
        retain_graph = retain_graph or create_graph

        # ترتيب طوبولوجي بدون عودية
        order, visited = [], set()
        stack = [(self, False)]
        while stack:
            node, parents_done = stack.pop()
            if parents_done:
                order.append(node)
            elif node not in visited:
                visited.add(node)
                stack.append((node, True))
                if node.creator is not None:
                    if node.creator.inputs is None:
                        raise RuntimeError("graph was freed, use retain_graph=True")
                    stack.extend((p, False) for p in node.creator.inputs)

        with F.set_grad(create_graph):
            grads = {self: _as_tensor(gradient)}
            for node in reversed(order):
                grad = grads.pop(node, None)
                if grad is None:
                    continue
                fn = node.creator
                if fn is None:  # ورقة: منراكم
                    if node.grad is not None:
                        node.grad = node.grad + grad
                    else:
                        node.grad = grad if create_graph else Tensor(grad.data.copy())
                    continue
                for parent, g in zip(fn.inputs, fn.backward(grad)):
                    if parent.requires_grad:
                        g = F.unbroadcast(g, parent.shape)
                        grads[parent] = grads[parent] + g if parent in grads else g

        if not retain_graph:  # تحرير الذاكرة
            for node in order:
                if node.creator is not None:
                    node.creator.inputs = None

    def __repr__(self):
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"


def _as_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x)
