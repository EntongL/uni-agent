import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(x_ptr, out_ptr, N, exponent, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
    # torch.pow(x, exponent) with integer exponent: repeated multiplication.
    if exponent == 2:
        xp = x * x
    elif exponent == 3:
        xp = x * x * x
    elif exponent == 4:
        x2 = x * x
        xp = x2 * x2
    else:
        xp = tl.math.exp(exponent * tl.math.log(x))
    m = tl.max(xp, axis=0)
    v = tl.exp(xp - m)
    v = tl.where(mask, v, 0.0)
    total = tl.sum(v, axis=0)
    result = v / total
    tl.store(out_ptr + base + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, exponent):
        super().__init__()
        self.dim = dim
        self.exponent = exponent

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.dim]
        BLOCK_N = triton.next_power_of_2(N)
        _pow_softmax_kernel[(x.shape[0],)](
            x, out, N, self.exponent, BLOCK_N=BLOCK_N
        )
        return out
