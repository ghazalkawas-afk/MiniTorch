from ..tensor import Tensor


class Parameter(Tensor):
    def __init__(self, data):
        super().__init__(data, requires_grad=True)


class Module:
    def __init__(self):
        object.__setattr__(self, "_params", {})    # dict حتى يضل الترتيب ثابت
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "training", True)

    def __setattr__(self, name, value):
        self._params.pop(name, None)
        self._modules.pop(name, None)
        if isinstance(value, Parameter):
            self._params[name] = None
        elif isinstance(value, Module):
            self._modules[name] = None
        object.__setattr__(self, name, value)

    def _walk(self):
        for name in self._params:
            yield getattr(self, name)
        for name in self._modules:
            yield from getattr(self, name)._walk()

    def parameters(self):
        seen = set()
        for p in self._walk():
            if p not in seen:
                seen.add(p)
                yield p

    def train(self, mode=True):
        self.training = mode
        for name in self._modules:
            getattr(self, name).train(mode)
        return self

    def eval(self):
        return self.train(False)

    def forward(self, *inputs):
        raise NotImplementedError

    def __call__(self, *inputs):
        return self.forward(*inputs)


class ModuleList(Module):
    def __init__(self, modules=()):
        super().__init__()
        for m in modules:
            self.append(m)

    def append(self, module):
        setattr(self, str(len(self._modules)), module)

    def __getitem__(self, i):
        return getattr(self, str(range(len(self))[i]))

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return (self[i] for i in range(len(self)))


class Sequential(ModuleList):
    def __init__(self, *modules):
        super().__init__(modules)

    def forward(self, x):
        for m in self:
            x = m(x)
        return x
