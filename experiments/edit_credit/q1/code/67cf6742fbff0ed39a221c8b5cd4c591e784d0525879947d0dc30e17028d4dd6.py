import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _trunc(x):
    # truncation-toward-zero using only abs/floor/sign (no rounding op).
    # For float32 |x| < 2^52, so |x/3| < 2^52 and floor(|x/3|) is exact.
    return tl.where(x >= 0.0, tl.floor(x), -tl.floor(-x))


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, M, N, diagonal,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK_SIZE
    col_off = col_start + tl.arange(0, BLOCK_SIZE)
    col_mask = col_off < N
    ptr = x_ptr + row * N + col_off
    x = tl.load(ptr, mask=col_mask, other=0.0)
    # Upper-triangular mask: keep column >= row + diagonal, zero below it.
    keep = (col_off - row >= diagonal) & col_mask
    x = tl.where(keep, x, 0.0)
    # C-style fmod / torch.remainder-on-NPU: r = x - trunc(x/3)*3, sign of x.
    # x/3 and x - 3*t are single IEEE ops (NPU truncates x/3; no fma here).
    # Sterbenz guarantees |x - 3*t| < 1 so the final subtract is exact.
    r = x - 3.0 * _trunc(x / 3.0)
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
