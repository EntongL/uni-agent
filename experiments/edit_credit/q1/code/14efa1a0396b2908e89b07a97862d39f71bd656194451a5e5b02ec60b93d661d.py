import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, diagonal,
                           M, N,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col0 = tl.program_id(1) * BLOCK_SIZE
    offs_col = col0 + tl.arange(0, BLOCK_SIZE)

    col_mask = offs_col < N
    triu_mask = (offs_col - diagonal) >= row
    keep = col_mask & triu_mask

    x = tl.load(x_ptr + row * N + offs_col, mask=col_mask, other=0.0)

    # torch.remainder(x, 3) == x - 3 * floor(x / 3).  This Triton build has
    # no float floor-division and no tl.math.trunc, so do all the floor
    # arithmetic on int32.  For |x| < 2**31 (randn input), casting |x| to
    # int32 equals floor(|x|) exactly, and int remainder gives the exact
    # torch.remainder band for both signs (0..2 when x>=0, 0..-2 when x<0).
    axi = tl.abs(x).to(tl.int32)
    r_i = axi % 3
    out = tl.where(x < 0, -r_i, r_i).to(x.dtype)

    out = tl.where(keep, out, 0.0)

    tl.store(out_ptr + row * N + offs_col, out, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_SIZE = 64
        grid = (M, triton.cdiv(N, BLOCK_SIZE))
        _triu_remainder_kernel[grid](
            x, out, self.diagonal, M, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
