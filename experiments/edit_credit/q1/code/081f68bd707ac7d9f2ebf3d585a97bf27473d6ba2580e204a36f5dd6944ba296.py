import torch
import triton
import triton.language as tl


@triton.jit
def _triu_neg_kernel(x_ptr, out_ptr,
                     M, N, diagonal,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_M
    col_start = tl.program_id(1) * BLOCK_N

    rows = row_start + tl.arange(0, BLOCK_M)
    cols = col_start + tl.arange(0, BLOCK_N)

    x_ptrs = x_ptr + rows[:, None] * N + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    vals = tl.load(x_ptrs, mask=mask, other=0.)

    # triu keeps where col - row >= diagonal
    keep = (cols[None, :] - rows[:, None]) >= diagonal
    vals = tl.where(mask & keep, vals, 0.)
    vals = -vals
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size, diagonal):
        super().__init__()
        self.diagonal = diagonal
        self.size = size

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_neg_kernel[grid](x, out, M, N, self.diagonal,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
