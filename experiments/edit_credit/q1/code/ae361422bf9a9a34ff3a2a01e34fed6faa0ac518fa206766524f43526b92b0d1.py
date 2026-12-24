import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _identity_kernel(X, OUT, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    xbase = X + row * N
    obase = OUT + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(xbase + offs, mask=mask)
    tl.store(obase + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _identity_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
