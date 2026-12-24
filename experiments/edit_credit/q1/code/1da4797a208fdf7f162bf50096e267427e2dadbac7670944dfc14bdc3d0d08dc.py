import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(x_ptr, out_ptr, N, exponent, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    v = tl.math.pow(x, exponent)
    vmax = tl.max(v, axis=0)
    e = tl.exp(v - vmax)
    denom = tl.sum(e, axis=0)
    tl.store(out_ptr + base + offs, e / denom, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, exponent):
        super().__init__()
        self.dim = dim
        self.exponent = exponent

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[self.dim]
        rows = x.numel() // N
        BLOCK_N = triton.next_power_of_2(N)
        _pow_softmax_kernel[(rows,)](x, out, N, self.exponent, BLOCK_N=BLOCK_N)
        return out
