import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x1 = tl.load(X1 + row * N + offs, mask=mask, other=1.0)
    x2 = tl.load(X2 + row * N + offs, mask=mask, other=1.0)
    diff = x1 - x2
    # direct product reduction over the row, identity 1.0 -> torch.prod(dim=1)
    prod = tl.reduce(diff, 0, lambda a, b: a * b, 1.0)
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty(M, device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
