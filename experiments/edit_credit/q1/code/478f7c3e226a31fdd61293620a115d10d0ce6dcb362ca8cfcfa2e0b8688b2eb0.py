import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_norm_kernel(x_ptr, y_ptr, out_ptr,
                          M, N,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_M
    col_start = tl.program_id(1) * BLOCK_N

    rows = row_start + tl.arange(0, BLOCK_M)
    cols = col_start + tl.arange(0, BLOCK_N)

    row_mask = rows < M
    col_mask = cols < N

    x_vals = tl.load(x_ptr + rows, mask=row_mask, other=0.0)  # (BLOCK_M,)
    y_vals = tl.load(y_ptr + cols, mask=col_mask, other=0.0)  # (BLOCK_N,)

    # broadcast: x_vals[:, None]^2 + y_vals[None, :]^2
    sq = x_vals[:, None] * x_vals[:, None] + y_vals[None, :] * y_vals[None, :]
    norm = tl.sqrt(sq)

    out_offset = (rows[:, None] * N + cols[None, :])
    tl.store(out_ptr + out_offset, norm, mask=row_mask[:, None] & col_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, x, y):
        M = x.shape[0]
        N = y.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _meshgrid_norm_kernel[grid](x, y, out, M, N,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
