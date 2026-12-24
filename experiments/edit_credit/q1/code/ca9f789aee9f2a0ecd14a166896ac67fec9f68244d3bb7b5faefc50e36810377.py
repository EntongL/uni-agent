import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(X, O, C: tl.constexpr, B: tl.constexpr):
    c = tl.arange(0, C)
    b = tl.arange(0, B)
    x = tl.load(X + b)
    val = (c[None, :] == x[:, None]).to(tl.float32)
    tl.store(O + b[:, None] * C + c[None, :], val)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C = self.classes
        out = torch.empty((B, C), device=x.device, dtype=torch.float32)
        _one_hot_kernel[(1,)](x, out, C=C, B=B)
        return out


def get_inputs():
    batch_size = 32
    classes = 10
    return [torch.randint(0, classes, (batch_size,))]


def get_init_inputs():
    return [10, 512]
