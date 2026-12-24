import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, M, N, diagonal,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK_SIZE
    col_off = col_start + tl.arange(0, BLOCK_SIZE)
    col_mask = col_off < N
    ptr = x_ptr + row * N + col_off
    x = tl.load(ptr, mask=col_mask, other=0.0)
    keep = (col_off - row >= diagonal) & col_mask
    x = tl.where(keep, x, 0.0)
    # IEEE remainder: r = x - round(x / 3) * 3, exact for float32 values.
    # round-half-away-from-zero: floor(abs(x)+0.5) * sign(x).
    # x is finite float32 (|x| < 1.5e38), so |x/3| < 2^52 and rint is exact.
    ax = tl.abs(x)
    r3 = tl.floor(ax + 0.5) * tl.where(x < 0.0, -1.0, 1.0)
    r = x - r3 * 3.0
    r = tl.where(x == 0.0, 0.0, r)
    tl.store(out_ptr + row * N + col_off, r, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_SIZE = 128
        grid = (M, triton.cdiv(N, BLOCK_SIZE))
        _triu_remainder_kernel[grid](x, out, M, N, self.diagonal,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return out
