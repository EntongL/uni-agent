import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_kernel(X, OUT, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + base + cols, mask=mask)
    tl.store(OUT + base + cols, x * x, mask=mask)


@triton.jit
def _layer_norm_kernel(X, OUT, N, EPS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + base + cols, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / N
    centered = x - mean
    var = tl.sum(centered * centered, axis=0) / N
    inv = 1.0 / tl.sqrt(var + EPS)
    y = centered * inv
    tl.store(OUT + base + cols, y, mask=mask)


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
