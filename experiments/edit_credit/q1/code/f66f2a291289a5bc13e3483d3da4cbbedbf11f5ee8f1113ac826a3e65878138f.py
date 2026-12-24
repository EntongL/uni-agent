import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_diff_kernel(x1_ptr, x2_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base1 = x1_ptr + row * N
    base2 = x2_ptr + row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    a = tl.load(base1 + offs, mask=mask, other=0.0)
    b = tl.load(base2 + offs, mask=mask, other=0.0)
    diff = a - b
    prod_masked = tl.where(mask, diff, 1.0)
    # cumprod gives per-lane prefix product; the last valid lane (index N-1)
    # holds the full product. Pick it out with a one-hot selector.
    c = tl.cumprod(prod_masked, axis=0)
    last = (N - 1) - tl.arange(0, BLOCK_N)
    sel = tl.where(last == 0, 1.0, 0.0)
    prod = tl.sum(c * sel, axis=0)
    tl.store(out_ptr + row, prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(N)
        _prod_diff_kernel[(M,)](x1, x2, out, M, N, BLOCK_N=BLOCK_N)
        return out
