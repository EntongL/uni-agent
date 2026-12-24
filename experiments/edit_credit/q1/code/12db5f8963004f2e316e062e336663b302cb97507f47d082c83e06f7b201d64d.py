import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_kernel(x1_ptr, x2_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x1 = tl.load(x1_ptr + base + offs, mask=mask, other=0.0)
    x2 = tl.load(x2_ptr + base + offs, mask=mask, other=0.0)
    diff = x1 - x2

    # Masked tail lanes contribute identity 1.0 so the product is exact.
    vals = tl.where(mask, diff, 1.0)

    # Pairwise product reduction via reshape; BLOCK_N is a power of two.
    vals = tl.reshape(vals, (BLOCK_N // 2, 2))
    vals = vals[:, 0] * vals[:, 1]

    vals = tl.reshape(vals, (BLOCK_N // 4, 2))
    vals = vals[:, 0] * vals[:, 1]

    vals = tl.reshape(vals, (BLOCK_N // 8, 2))
    vals = vals[:, 0] * vals[:, 1]

    vals = tl.reshape(vals, (BLOCK_N // 16, 2))
    vals = vals[:, 0] * vals[:, 1]

    vals = tl.reshape(vals, (BLOCK_N // 32, 2))
    vals = vals[:, 0] * vals[:, 1]

    vals = tl.reshape(vals, (BLOCK_N // 64, 2))
    vals = vals[:, 0] * vals[:, 1]

    vals = tl.reshape(vals, (BLOCK_N // 128, 2))
    vals = vals[:, 0] * vals[:, 1]

    vals = tl.reshape(vals, (BLOCK_N // 256, 2))
    vals = vals[:, 0] * vals[:, 1]

    vals = tl.reshape(vals, (BLOCK_N // 512, 2))
    vals = vals[:, 0] * vals[:, 1]

    vals = tl.reshape(vals, (BLOCK_N // 1024, 2))
    vals = vals[:, 0] * vals[:, 1]

    # Final scalar (BLOCK_N <= 1024 here)
    tl.store(out_ptr + row, vals)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _row_prod_kernel[(M,)](x1, x2, out, N, BLOCK_N=BLOCK_N)
        return out
