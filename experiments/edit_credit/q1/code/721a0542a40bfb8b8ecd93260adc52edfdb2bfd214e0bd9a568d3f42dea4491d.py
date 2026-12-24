import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_diff_kernel(X1, X2, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base1 = X1 + row * N
    base2 = X2 + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    a = tl.load(base1 + offs)
    b = tl.load(base2 + offs)
    d = a - b
    p = tl.prod(d, 0)
    tl.store(OUT + row, p)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        R, N = x1.shape
        out = torch.empty((R,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_diff_kernel[(R,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
