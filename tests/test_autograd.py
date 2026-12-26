import sys
from importlib import import_module
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
nn = import_module(next(root.glob("*MiniNN")).name)
Tensor = nn.Tensor


def gradcheck(f, *shapes, h=1e-6):
    rng = np.random.default_rng(0)
    xs = [Tensor(rng.uniform(0.5, 2, s), requires_grad=True) for s in shapes]
    f(*xs).sum().backward()
    for x in xs:
        num = np.zeros_like(x.data)
        for i in np.ndindex(x.shape):
            old = x.data[i]
            x.data[i] = old + h
            plus = f(*xs).data.sum()
            x.data[i] = old - h
            minus = f(*xs).data.sum()
            x.data[i] = old
            num[i] = (plus - minus) / (2 * h)
        assert np.allclose(x.grad.data, num, atol=1e-5), (x.grad.data, num)


gradcheck(lambda a, b: a + b, (3, 4), (4,))
gradcheck(lambda a, b: a - b, (3, 1), (1, 4))
gradcheck(lambda a, b: a * b / (a + 1), (2, 3), (2, 3))
gradcheck(lambda a: -(a ** 3), (3,))
gradcheck(lambda a, b: (a @ b) ** 2, (2, 3, 4), (4, 2))
gradcheck(lambda a: a.sum(1) ** 2, (2, 3, 4))
gradcheck(lambda a: a.mean(0, keepdim=True) ** 2, (3, 4))
gradcheck(lambda a: a.reshape(4, 3).transpose(0, 1).exp().log() ** 2, (3, 4))

# تراكم المشتقات
w = Tensor(2.0, requires_grad=True)
(w * 3).backward()
(w * 3).backward()
assert w.grad.data == 6

# المشتق الثاني
x = Tensor(2.0, requires_grad=True)
(x ** 3).backward(create_graph=True)
first, x.grad = x.grad, None
first.backward()
assert first.data == 12 and x.grad.data == 12

# تحرير الغراف
y = x * x
y.backward()
try:
    y.backward()
    raise AssertionError("should fail")
except RuntimeError:
    pass

with nn.no_grad():
    assert (x * x).creator is None

# سلسلة طويلة
z = x
for _ in range(5000):
    z = z + 1
z.backward()

print("ALL TESTS PASSED")
