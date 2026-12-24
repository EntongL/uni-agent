import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_fwd_kernel(X, W, B, Out, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0)
    x = x * x
    mean = tl.sum(x, axis=0) / N
    xh = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xh * xh, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    y = xh * rstd * w + b
    tl.store(Out + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.in_features
        BLOCK_SIZE = triton.next_power_of_2(N)
        _ln_fwd_kernel[(x.shape[0],)](
            x, self.weight, self.bias, out, N, self.eps, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
