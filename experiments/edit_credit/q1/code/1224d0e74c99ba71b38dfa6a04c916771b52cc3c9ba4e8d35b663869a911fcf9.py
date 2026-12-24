import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    tl.store(Out + offs, x * x, mask=mask)


@triton.jit
def _layernorm_kernel(X, W, B, Out, N, eps, BLOCK: tl.constexpr):
    # one program per row; N == in_features fits in BLOCK
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / N
    diff = x - mean
    var = tl.sum(diff * diff) / N
    rstd = tl.math.rsqrt(var + eps)
    y = diff * rstd
    w = tl.load(W + offs, mask=mask, other=1.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    tl.store(Out + row * N + offs, y * w + b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps
        self.weight = torch.ones(in_features)
        self.bias = torch.zeros(in_features)

    def forward(self, x):
        squared = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid_sq = (triton.cdiv(n, block),)
        _square_kernel[grid_sq](x, squared, n, BLOCK=block)
        out = torch.empty_like(x)
        rows = x.shape[0]
        block_n = 512
        _layernorm_kernel[(rows,)](squared, self.weight, self.bias, out,
                                   self.in_features, self.eps, BLOCK=block_n)
        return out
