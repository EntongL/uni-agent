import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_add_kernel(x, detach, tril, out,
                     M, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_M
    col_start = tl.program_id(1) * BLOCK_N

    row_offsets = row_start + tl.arange(0, BLOCK_M)
    col_offsets = col_start + tl.arange(0, BLOCK_N)

    row_idx = row_offsets[:, None]
    col_idx = col_offsets[None, :]

    mask = (row_idx < M) & (col_idx < N)
    tril_mask = col_idx <= row_idx  # keep main diagonal and below

    x_val = tl.load(x + row_idx * N + col_idx, mask=mask)
    # apply tril: zero out elements above the diagonal
    x_val = tl.where(tril_mask, x_val, 0.0)

    d_val = tl.load(detach + row_idx * N + col_idx, mask=mask)
    t_val = tl.load(tril + row_idx * N + col_idx, mask=mask)

    result = x_val + d_val + t_val
    tl.store(out + row_idx * N + col_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, detach_shape, tril_shape):
        super().__init__()
        self.detach = nn.Parameter(torch.randn(detach_shape))
        self.tril = nn.Parameter(torch.randn(tril_shape))

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tril_add_kernel[grid](x, self.detach, self.tril, out, M, N,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
