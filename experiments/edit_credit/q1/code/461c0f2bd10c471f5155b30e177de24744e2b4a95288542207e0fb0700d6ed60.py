import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_kernel(X, OUT, N, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    vals = tl.load(X + r * N + cols, mask=m)
    tl.store(OUT + r * N + cols, vals * vals, mask=m)


@triton.jit
def _layer_norm_kernel(X, OUT, N, EPS, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    vals = tl.load(X + r * N + cols, mask=m, other=0.0)
    mean = tl.sum(vals, axis=0) / N
    d = vals - mean
    var = tl.sum(d * d, axis=0) / N
    tl.store(OUT + r * N + cols, d / tl.sqrt(var + EPS), mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps

    def forward(self, x):
        n = self.in_features
        x = x.contiguous()
        sq = torch.empty_like(x)
        block = 1
        while block < n:
            block *= 2
        rows = x.shape[0]
        _square_kernel[(rows,)](x, sq, n, BLOCK=block)
        out = torch.empty_like(x)
        _layer_norm_kernel[(rows,)](sq, out, n, self.layer_norm_eps, BLOCK=block)
        return out
