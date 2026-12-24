import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_tril_kernel(x_ptr, out_ptr,
                       batch_size, M, N,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    batch = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    row_start = pid_m * BLOCK_M
    col_start = pid_n * BLOCK_N

    rows = row_start + tl.arange(0, BLOCK_M)
    cols = col_start + tl.arange(0, BLOCK_N)

    x_base = x_ptr + batch * M * N
    offsets = rows[:, None] * N + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)

    x = tl.load(x_base + offsets, mask=mask)
    y = tl.log1p(x)
    tril_mask = (rows[:, None] >= cols[None, :]) & mask
    y = tl.where(tril_mask, y, 0)

    out_base = out_ptr + batch * M * N
    tl.store(out_base + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        batch_size, M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (batch_size, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _log1p_tril_kernel[grid](x, out, batch_size, M, N,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
