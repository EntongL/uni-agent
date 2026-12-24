import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_diff_kernel(x1_ptr, x2_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(x1_ptr + row * N + offs, mask=mask, other=1.0)
    b = tl.load(x2_ptr + row * N + offs, mask=mask, other=1.0)
    d = a - b
    d = tl.where(mask, d, 1.0)
    cp = tl.cumprod(d, axis=0)
    last = tl.sum(tl.where(offs == (BLOCK_SIZE - 1), cp, 0.0), axis=0)
    tl.store(out_ptr + row, last)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_diff_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
