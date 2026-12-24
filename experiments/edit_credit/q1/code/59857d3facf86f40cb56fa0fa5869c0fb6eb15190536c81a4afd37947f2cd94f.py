import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask)
    tl.store(Out + base + offs, x * x, mask=mask)


@triton.jit
def _layernorm_kernel(X, W, B, Out, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask)
    mean = tl.sum(x) / N
    centered = x - mean
    var = tl.sum(centered * centered) / N
    inv = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + offs, mask=mask)
    b = tl.load(B + offs, mask=mask)
    y = centered * inv * w + b
    tl.store(Out + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.weight = torch.ones(in_features)
        self.bias = torch.zeros(in_features)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        n = self.in_features
        # square into a temp buffer
        sq = torch.empty_like(x)
        _square_kernel[(n_rows,)](x, sq, n, BLOCK=n)
        _layernorm_kernel[(n_rows,)](
            sq, self.weight, self.bias, out, n, self.layer_norm_eps, BLOCK=n
        )
        return out
