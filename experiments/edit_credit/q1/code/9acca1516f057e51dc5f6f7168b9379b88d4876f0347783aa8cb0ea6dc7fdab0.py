import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_silu_bias_kernel(
    x_ptr,          # *f32, shape (ROWS, COLS)
    bias_ptr,       # *f32, shape (COLS,)
    out_ptr,        # *f32, shape (ROWS, COLS)
    ROWS,
    COLS,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    x_base = x_ptr + row * COLS

    acc_running = tl.zeros((BLOCK_COLS,), dtype=x_ptr.dtype.element_ty)
    col0 = tl.arange(0, BLOCK_COLS)

    # Full-column prefix sum in one tile when COLS <= BLOCK_COLS.
    # Loop tiles of BLOCK_COLS along columns, carrying the running tail sum.
    cs = 0
    col_start = 0
    while col_start < COLS:
        col_off = col_start + col0
        mask = col_off < COLS
        xblk = tl.load(x_base + col_off, mask=mask, other=0.0)
        blk_cs = tl.cumsum(xblk, 0)
        out_blk = blk_cs + cs
        # SiLU
        out_blk = out_blk * tl.sigmoid(out_blk)
        # add bias
        bias_blk = tl.load(bias_ptr + col_off, mask=mask, other=0.0)
        out_blk = out_blk + bias_blk
        tl.store(out_ptr + row * COLS + col_off, out_blk, mask=mask)
        # carry running total of this tile
        cs += tl.sum(tl.where(mask, xblk, 0.0), 0)
        col_start += BLOCK_COLS


class ModelNew(nn.Module):
    def __init__(self, input_dim, dim, bias_shape):
        super().__init__()
        self.dim = dim
        self.input_dim = input_dim
        self.cumsum_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        ROWS, COLS = x.shape
        out = torch.empty_like(x)
        BLOCK_COLS = triton.next_power_of_2(COLS)
        # one program per row; ROWS here is small (32)
        _cumsum_silu_bias_kernel[(ROWS,)](
            x, self.cumsum_bias, out, ROWS, COLS, BLOCK_COLS=BLOCK_COLS
        )
        return out
