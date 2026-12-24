import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(x1, x2, out, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base1 = x1 + row * N
    base2 = x2 + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    a = tl.load(base1 + offs, mask=mask)
    b = tl.load(base2 + offs, mask=mask)
    diff = a - b
    prod = tl.prod(diff, axis=0)
    tl.store(out + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _prod_kernel[(M,)](x1, x2, out, M, N, BLOCK_N=BLOCK_N)
        return out
