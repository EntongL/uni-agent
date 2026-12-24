import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    nz = tl.abs(x) > 0.0
    any_val = tl.sum(nz.to(tl.float32), axis=0) > 0.0
    tl.store(Out + row, any_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        B, N = x.shape
        a = torch.empty((B, 1), device=x.device, dtype=torch.bool)
        BLOCK_N = triton.next_power_of_2(N)
        _any_kernel[(B,)](x, a, N, BLOCK_N=BLOCK_N)

        y = (a + self.bias).float()
        SQRT2 = 1.4142135623730951
        KAPPA = 0.7978845608028654
        inner = SQRT2 * (y + KAPPA * y * y * y)
        t = 1.0 / (1.0 + torch.exp(-inner))
        out = 0.5 * y * (1.0 + t)
        return out
