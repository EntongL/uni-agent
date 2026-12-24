import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, M, N, diagonal,
                           BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    row_mask = rows < M
    col_mask = cols < N
    mask = row_mask[:, None] & col_mask[None, :]
    # triu with diagonal: keep where col - row >= diagonal
    triu_mask = (cols[None, :] - rows[:, None]) >= diagonal
    keep = mask & triu_mask
    vals = tl.load(x_ptr + rows[:, None] * N + cols[None, :],
                   mask=mask, other=0)
    # remainder with 3, matching torch.remainder (sign of dividend)
    result = tl.where(keep, vals - 3 * tl.floor(vals / 3), 0)
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], result,
             mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BM, BN = 32, 64
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _triu_remainder_kernel[grid](
            x, out, M, N, self.diagonal,
            BM=BM, BN=BN,
        )
        return out
