import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(X, Out, N, exponent, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    # torch.pow(x, exponent) for integer exponent: handles negative bases.
    if exponent == 1:
        p = x
    elif exponent == 2:
        p = x * x
    elif exponent == 3:
        p = x * x * x
    elif exponent == 4:
        p = (x * x) * (x * x)
    else:
        p = tl.math.exp2(tl.log2(tl.abs(x)) * exponent) * tl.where(x < 0, -1.0, 1.0)
    m = tl.max(p, axis=0)
    e = tl.exp(p - m)
    e = tl.where(mask, e, 0.0)
    denom = tl.sum(e, axis=0)
    out = e / denom
    tl.store(Out + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, exponent):
        super().__init__()
        self.dim = dim
        self.exponent = exponent

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.dim]
        grid = (x.shape[0],)
        _pow_softmax_kernel[grid](
            x, out, N, self.exponent,
            BLOCK_N=triton.next_power_of_2(N),
        )
        return out
