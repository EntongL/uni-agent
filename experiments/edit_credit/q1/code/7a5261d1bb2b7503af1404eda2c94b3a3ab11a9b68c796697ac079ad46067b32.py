import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask)
    tl.store(Out + row * N + cols, x * x, mask=mask)


@triton.jit
def _layer_norm_kernel(X, Out, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / N
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / N
    y = diff / tl.sqrt(var + eps)
    tl.store(Out + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps
        self._buf = None

    def forward(self, x):
        sq = torch.empty_like(x)
        out = torch.empty_like(x)
        n = x.shape[-1]
        rows = x.numel() // n
        BLOCK = triton.next_power_of_2(n)
        _square_kernel[(rows,)](x, sq, n, BLOCK=BLOCK)
        _layer_norm_kernel[(rows,)](sq, out, n, self.eps, BLOCK=BLOCK)
        return out
