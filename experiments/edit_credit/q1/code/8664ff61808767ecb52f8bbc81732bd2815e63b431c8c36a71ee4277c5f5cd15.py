import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_triu_partial_kernel(X, Bias, PartialSums, ROWS: tl.constexpr, COLS: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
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
    partial_sum = tl.sum(result * mask2d)
    tl.store(PartialSums + tl.program_id(0) * tl.num_programs(1) + tl.program_id(1), partial_sum)


@triton.jit
def _reduce_kernel(PartialSums, Out, N: tl.constexpr, TOTAL: tl.constexpr, BLOCK: tl.constexpr):
    total = tl.zeros((1,), dtype=tl.float32)
    for i in range(0, N, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        vals = tl.load(PartialSums + idx, mask=idx < N, other=0.0)
        total += tl.sum(vals)
    tl.store(Out, total / TOTAL)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        rows, cols = x.shape[0], x.shape[1]
        BLOCK_R, BLOCK_C = 16, 128
        grid_r = triton.cdiv(rows, BLOCK_R)
        grid_c = triton.cdiv(cols, BLOCK_C)
        partial_sums = torch.empty(grid_r * grid_c, device=x.device, dtype=x.dtype)
        out = torch.empty(1, device=x.device, dtype=x.dtype)
        _bce_triu_partial_kernel[(grid_r, grid_c)](x, self.bias, partial_sums, rows, cols, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        _reduce_kernel[(1,)](partial_sums, out, grid_r * grid_c, rows * cols, BLOCK=256)
        return out
