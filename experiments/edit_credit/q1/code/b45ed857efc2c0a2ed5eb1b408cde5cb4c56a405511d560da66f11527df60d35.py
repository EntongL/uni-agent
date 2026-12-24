import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_kernel(X, OUT, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    tl.store(OUT + base + offs, x * x, mask=mask)


@triton.jit
def _layer_norm_kernel(X, W, B, OUT, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff) / N
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(W + offs, mask=mask, other=1.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    y = (diff * rstd) * w + b
    tl.store(OUT + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps
        self.weight = torch.ones(in_features)
        self.bias = torch.zeros(in_features)

    def forward(self, x):
        x = x.contiguous()
        sq = torch.empty_like(x)
        _square_kernel[(x.shape[0],)](x, sq, self.in_features,
                                      BLOCK=triton.next_power_of_2(self.in_features))
        out = torch.empty_like(x)
        _layer_norm_kernel[(x.shape[0],)](sq, self.weight, self.bias, out,
                                          self.in_features, self.eps,
                                          BLOCK=triton.next_power_of_2(self.in_features))
        return out
