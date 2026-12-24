import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(
    x_ptr, out_ptr, num_rows, num_cols, clamp_val,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    col_off = tl.program_id(1) * BLOCK_COLS
    cols = col_off + tl.arange(0, BLOCK_COLS)
    mask = cols < num_cols
    x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    denom = tl.sum(exp, axis=0)
    y = exp / denom
    tl.store(out_ptr + row * num_cols + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        out = torch.empty_like(x)
        num_cols = x.shape[1]
        num_rows = x.shape[0]
        BLOCK_COLS = triton.next_power_of_2(num_cols)
        grid = (num_rows, 1)
        _clamp_softmax_kernel[grid](
            x, out, num_rows, num_cols, self.clamp_val,
            BLOCK_ROWS=1, BLOCK_COLS=BLOCK_COLS,
        )
        return out
