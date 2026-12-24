import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stage1_col_exclusive(X, COLS, R, BLOCK_R: tl.constexpr):
    # pid0 = row r of x, pid1 = column c.
    # Computes the exclusive prefix sum of x[0:r, c] (the values repeated into
    # output rows r*R .. r*R+R-1).
    offs_r = tl.arange(0, BLOCK_R)
    offs_c = pid1
    mask_r = offs_r < R
    vals = tl.load(X + offs_r * COLS + offs_c, mask=mask_r, other=0.0)
    incl, _ = tl.associative_scan(vals, 0, tl.cumsum)
    excl = tl.cumsum(vals, 0) - vals
    tl.store(COLS + offs_r * COLS + offs_c, excl, mask=mask_r)


@triton.jit
def _stage2_scatter(X, COLS, OUT, R, BLOCK_R: tl.constexpr):
    # pid0 = output row o, pid1 = column c.
    # out[o, c] = x[o//R, c] + exclusive_prefix(o//R, c)
    r = pid0 // R
    offs_r = tl.arange(0, BLOCK_R)
    mask_r = offs_r < R
    base = pid1
    val = tl.load(X + r * COLS + base, mask=mask_r, other=0.0)
    excl = tl.load(COLS + r * COLS + base, mask=mask_r, other=0.0)
    tl.store(OUT + pid0 * COLS + base, val + excl, mask=mask_r)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        x = x.contiguous()
        repeats = self.repeats
        in_rows, in_cols = x.shape
        out_rows = in_rows * repeats
        dev = x.device

        cols = torch.empty((in_rows, in_cols), device=dev, dtype=x.dtype)
        out = torch.empty((out_rows, in_cols), device=dev, dtype=x.dtype)

        BLOCK_R = triton.next_power_of_2(in_rows)
        _stage1_col_exclusive[(in_rows, in_cols)](x, cols, in_rows, BLOCK_R=BLOCK_R)
        _stage2_scatter[(out_rows, in_cols)](x, cols, out, repeats, BLOCK_R=BLOCK_R)
        return out
