import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowprod_kernel(x1_ptr, x2_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(x1_ptr + row * N + offs, mask=mask)
    b = tl.load(x2_ptr + row * N + offs, mask=mask)
    x = a - b
    x = tl.where(mask, x, 1.0)
    cp = tl.cumprod(x, 0)
    # The full row product is the last valid entry of the cumulative product.
    sel = (offs == N - 1).to(x.dtype)
    prod = tl.sum(cp * sel, 0)
    tl.store(out_ptr + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _rowprod_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
