import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_kernel(x1_ptr, x2_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(x1_ptr + row * N + offs, mask=mask)
    b = tl.load(x2_ptr + row * N + offs, mask=mask)
    diff = a - b
    # masked positions get 1.0 so they don't affect the running product
    diff = tl.where(mask, diff, 1.0)
    running = tl.cumprod(diff, axis=0)
    # the last element of the running product is the full row product
    last = tl.sum(tl.where(offs == BLOCK_SIZE - 1, running, 0.0), axis=0)
    tl.store(out_ptr + row, last)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _row_prod_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
