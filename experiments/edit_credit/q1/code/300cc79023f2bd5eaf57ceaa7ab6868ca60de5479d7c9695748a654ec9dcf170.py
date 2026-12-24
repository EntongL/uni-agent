import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_kernel(x1_ptr, x2_ptr, out_ptr, N, ROWS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    r0 = pid * ROWS
    offs_r = r0 + tl.arange(0, ROWS)
    offs_c = tl.arange(0, BLOCK_SIZE)
    col_mask = offs_c < N
    offs = offs_r[:, None] * N + offs_c[None, :]
    a = tl.load(x1_ptr + offs, mask=col_mask[None, :], other=0.0).to(tl.float32)
    b = tl.load(x2_ptr + offs, mask=col_mask[None, :], other=0.0).to(tl.float32)
    d = a - b
    d = tl.where(col_mask[None, :], d, 1.0)
    cp = tl.cumprod(d, axis=1)
    val = tl.max(cp, axis=1)
    tl.store(out_ptr + offs_r, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty(M, dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        ROWS = 1
        _row_prod_kernel[(M // ROWS,)](x1, x2, out, N, ROWS=ROWS, BLOCK_SIZE=BLOCK_SIZE)
        return out
