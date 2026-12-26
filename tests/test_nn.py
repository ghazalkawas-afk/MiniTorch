import sys
from importlib import import_module
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
name = next(root.glob("*MiniNN")).name
lib = import_module(name)
nn = import_module(name + ".nn")
Tensor = lib.Tensor
np.random.seed(0)


def check(f, tensors, h=1e-6):
    for t in tensors:
        t.grad = None
    out = f()
    weights = Tensor(np.random.rand(*out.shape))
    (out * weights).sum().backward()
    for t in tensors:
        num = np.zeros_like(t.data)
        for i in np.ndindex(t.shape):
            old = t.data[i]
            t.data[i] = old + h
            plus = (f().data * weights.data).sum()
            t.data[i] = old - h
            minus = (f().data * weights.data).sum()
            t.data[i] = old
            num[i] = (plus - minus) / (2 * h)
        assert np.allclose(t.grad.data, num, atol=1e-4)


def leaf(*shape):
    return Tensor(np.random.randn(*shape), requires_grad=True)


for layer, x in [
    (nn.Linear(3, 2), leaf(4, 3)),
    (nn.Conv2d(2, 3, 3, stride=2, padding=1), leaf(2, 2, 5, 5)),
    (nn.MaxPool2d(2), leaf(2, 2, 4, 4)),
    (nn.BatchNorm2d(2), leaf(3, 2, 3, 3)),
    (nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Sigmoid(), nn.Tanh(), nn.Softmax()), leaf(2, 3)),
    (nn.RNNCell(3, 4), leaf(2, 3)),
]:
    check(lambda: layer(x), [x, *layer.parameters()])

cell, x = nn.LSTMCell(3, 2), leaf(2, 3)


def unroll():
    state = None
    for _ in range(3):
        state = cell(x, state)
    return state[0]


check(unroll, [x, *cell.parameters()])
logits = leaf(3, 4)
check(lambda: nn.CrossEntropyLoss()(logits, np.array([0, 3, 1])), [logits])
check(lambda: nn.MSELoss()(logits, np.ones((3, 4))), [logits])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(2, 8), nn.Linear(8, 1)])

    def forward(self, x):
        return self.layers[1](nn.Tanh()(self.layers[0](x)))


model = Net()
assert len(list(model.parameters())) == 4
X = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = Tensor([[0], [1], [1], [0]])
for _ in range(2000):
    for p in model.parameters():
        p.grad = None
    loss = nn.MSELoss()(model(X), Y)
    loss.backward()
    for p in model.parameters():
        p.data -= 0.1 * p.grad.data
assert loss.data < 0.01, loss.data
print("ALL TESTS PASSED")
