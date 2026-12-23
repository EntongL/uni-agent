import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_kernel(in_ptr, out_ptr, row_stride, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    row_base = in_ptr + row * row_stride
    out_base = out_ptr + row * row_stride

    # Pass 1: find max over the whole row.
    x_max = float('-inf')
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        x = tl.load(row_base + offs, mask=mask, other=float('-inf'))
        x_max = tl.maximum(x_max, tl.max(x, axis=0))

    # Pass 2: compute exp(x - max) and sum.
    sum_exp = 0.0
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        x = tl.load(row_base + offs, mask=mask, other=float('-inf'))
        exp = tl.exp(x - x_max)
        exp = tl.where(mask, exp, 0.0)
        sum_exp += tl.sum(exp, axis=0)

    log_sum = tl.log(sum_exp)

    # Pass 3: write out log-softmax.
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        x = tl.load(row_base + offs, mask=mask, other=float('-inf'))
        result = (x - x_max) - log_sum
        tl.store(out_base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        row_stride = x.stride(0)
        grid = (n_rows,)
        _log_softmax_kernel[grid](x, out, row_stride, n_rows, n_cols, BLOCK_SIZE=4096)
        return out
