import torch
import triton
import triton.language as tl


@triton.jit
def _tril_isnan_kernel(x_ptr, out_ptr, M, N, diagonal):
    row_start = tl.program_id(0) * BLOCK_ROW
    col_start = tl.program_id(1) * BLOCK_COL
    rows = row_start + tl.arange(0, BLOCK_ROW)
    cols = col_start + tl.arange(0, BLOCK_COL)
    row_mask = rows < M
    col_mask = cols < N
    mask = row_mask[:, None] & col_mask[None, :]
    x = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0)
    isnan_mask = tl.math.isnan(x)
    tril_mask = rows[:, None] >= cols[None, :] - diagonal
    result = isnan_mask & tril_mask & mask
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, matrix_size, diagonal):
        super().__init__()
        self.matrix_size = matrix_size
        self.diagonal = diagonal

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)
        BLOCK_ROW = 16
        BLOCK_COL = 16
        grid = (triton.cdiv(M, BLOCK_ROW), triton.cdiv(N, BLOCK_COL))
        _tril_isnan_kernel[grid](x, out, M, N, self.diagonal,
                                 BLOCK_ROW=BLOCK_ROW, BLOCK_COL=BLOCK_COL)
        return out
