import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1)
    offs = cols * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask)
    tl.store(Out + row * N + offs, x * x, mask=mask)


@triton.jit
def _layernorm_kernel(X, W, B, Out, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1)
    offs = cols * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask)
    mean = tl.sum(x) / N
    diff = tl.where(mask, x - mean, 0)
    var = tl.sum(diff * diff) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + offs, mask=mask)
    b = tl.load(B + offs, mask=mask)
    y = (x - mean) * rstd * w + b
    tl.store(Out + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        n = self.in_features
        sq = torch.empty_like(x)
        grid_sq = (x.shape[0], tl.cdiv(n, 512))
        _square_kernel[grid_sq](x, sq, n, BLOCK=512)
        out = torch.empty_like(x)
        grid_ln = (x.shape[0], tl.cdiv(n, 512))
        _layernorm_kernel[grid_ln](sq, self.weight, self.bias, out, n, self.eps, BLOCK=512)
        return out
