import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_triu_kernel(X, Bias, Out, ROWS: tl.constexpr, COLS: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    # x is [ROWS, COLS] treated as a single 2D matrix
    # triu with diagonal=1: target is 1 where row < col
    r0 = tl.program_id(0) * BLOCK_R
    c0 = tl.program_id(1) * BLOCK_C
    rows = r0 + tl.arange(0, BLOCK_R)
    cols = c0 + tl.arange(0, BLOCK_C)
    mask2d = (rows[:, None] < ROWS) & (cols[None, :] < COLS)
    ptrs = rows[:, None] * COLS + cols[None, :]
    vals = tl.load(X + ptrs, mask=mask2d, other=0.0)
    target = (rows[:, None] < cols[None, :]).to(vals.dtype)
    absx = tl.abs(vals)
    log_term = tl.log(1.0 + tl.exp(-absx))
    bce = tl.maximum(vals, 0.0) - vals * target + log_term
    bias_val = tl.load(Bias)
    result = bce + bias_val
    tl.store(Out + ptrs, result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape[0], x.shape[1]
        grid = (triton.cdiv(rows, 16), triton.cdiv(cols, 128))
        _bce_triu_kernel[grid](x, self.bias, out, rows, cols, BLOCK_R=16, BLOCK_C=128)
        return out
