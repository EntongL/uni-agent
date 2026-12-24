import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT,
                 M, N,
                 BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    x1 = tl.load(X1 + row * N + offs)
    x2 = tl.load(X2 + row * N + offs)
    diff = x1 - x2
    prod = tl.prod(diff, axis=0)
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty(M, dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_kernel[(M,)](x1, x2, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
