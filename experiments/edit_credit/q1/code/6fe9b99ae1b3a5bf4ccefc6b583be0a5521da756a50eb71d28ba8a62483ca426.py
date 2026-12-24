import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod1d_kernel(X1, X2, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base1 = X1 + row * N + offs
    base2 = X2 + row * N + offs
    x = tl.load(base1) - tl.load(base2)
    prod = tl.prod(x, axis=0)
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod1d_kernel[(M,)](x1, x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
