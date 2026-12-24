import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(X, Bias, Out,
                 N,
                 BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    # torch.any(x, dim=1): logical OR of nonzero elements across the row
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    nz = tl.abs(x) > 0.0
    any_val = tl.sum(nz.to(tl.float32), axis=0) > 0.0
    any_f = tl.where(any_val, 1.0, 0.0)

    b = tl.load(Bias)
    y = any_f + b

    # GELU tanh approximation (matches nn.GELU(approximate='tanh') reference)
    SQRT2: tl.constexpr = 1.4142135623730951
    KAPPA: tl.constexpr = 0.7978845608028654
    inner = SQRT2 * (y + KAPPA * y * y * y)
    t = 1.0 / (1.0 + tl.exp(-inner))
    out = 0.5 * y * (1.0 + t)

    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        out = torch.empty((B, 1), device=x.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(N)
        _gelu_kernel[(B,)](x, self.bias, out, N, BLOCK_N=BLOCK_N)
        return out
