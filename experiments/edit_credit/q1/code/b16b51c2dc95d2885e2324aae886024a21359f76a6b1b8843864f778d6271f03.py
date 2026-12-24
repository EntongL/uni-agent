import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_glu_kernel(X, Out, N, HALF,
                     BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    r0 = pid_r * BLOCK_R
    c0 = pid_c * BLOCK_C

    rows = r0 + tl.arange(0, BLOCK_R)
    cols = c0 + tl.arange(0, BLOCK_C)

    r_mask = rows < N
    c_mask = cols < N
    mask2d = r_mask[:, None] & c_mask[None, :]

    # diagonal global index equals rows where row == col
    is_diag = (rows[:, None] == cols[None, :])

    # glu diagonal value for position i: x[i] * sigmoid(x[HALF + i])
    rv = tl.where(r_mask, rows, 0)
    a = tl.load(X + rv, mask=r_mask, other=0.0)
    b = tl.load(X + HALF + rv, mask=r_mask, other=0.0)
    diagv = a * tl.sigmoid(b)  # shape [BLOCK_R]

    # build tile: where is_diag and within same index, take diagv[row] else 0
    # diagv broadcast along columns; only valid where row==col
    tile = tl.where(is_diag & mask2d, diagv[:, None], 0.0)

    out_ptrs = Out + rows[:, None] * N + cols[None, :]
    tl.store(out_ptrs, tile, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.half = input_size // 2

    def forward(self, x):
        x = x.contiguous()
        half = self.half
        N = half
        out = torch.empty((N, N), device=x.device, dtype=x.dtype)
        BLOCK_R = 64
        BLOCK_C = 64
        grid = (triton.cdiv(N, BLOCK_R), triton.cdiv(N, BLOCK_C))
        _diag_glu_kernel[grid](x, out, N, half,
                               BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out
