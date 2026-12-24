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

    # BLOCK_COLS >= COLS (next_power_of_2), so one masked tile covers the row.
    col0 = tl.arange(0, BLOCK_COLS)
    mask = col0 < COLS
    xblk = tl.load(x_base + col0, mask=mask, other=0.0)
    cs_row = tl.cumsum(xblk, 0)
    # SiLU
    out_blk = cs_row * tl.sigmoid(cs_row)
    # add bias
    bias_blk = tl.load(bias_ptr + col0, mask=mask, other=0.0)
    out_blk = out_blk + bias_blk
    tl.store(out_ptr + row * COLS + col0, out_blk, mask=mask)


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
        # one program per row; cumsum is along the (last) column axis
        _cumsum_silu_bias_kernel[(ROWS,)](
            x, self.cumsum_bias, out, ROWS, COLS, BLOCK_COLS=BLOCK_COLS
        )
        return out
