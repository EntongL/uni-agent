import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod1d_kernel(X1, X2, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x1 = tl.load(X1 + row * N + offs, mask=mask)
    x2 = tl.load(X2 + row * N + offs, mask=mask)
    x = x1 - x2
    x = tl.where(mask, x, 1.0)
    prod = tl.prod(x, axis=0)
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M = x1.shape[0]
        N = x1.shape[1]
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod1d_kernel[(M,)](x1, x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
