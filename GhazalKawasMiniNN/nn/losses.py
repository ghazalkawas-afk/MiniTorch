import numpy as np
from ..tensor import Tensor
from .module import Module


class MSELoss(Module):
    def forward(self, pred, target):
        return ((pred - target) ** 2).mean()


class CrossEntropyLoss(Module):
    def forward(self, logits, target):
        labels = np.asarray(getattr(target, "data", target)).astype(int)
        shifted = logits - Tensor(logits.data.max(axis=1, keepdims=True))
        log_probs = shifted - shifted.exp().sum(1, keepdim=True).log()
        return -log_probs[(np.arange(len(labels)), labels)].mean()
