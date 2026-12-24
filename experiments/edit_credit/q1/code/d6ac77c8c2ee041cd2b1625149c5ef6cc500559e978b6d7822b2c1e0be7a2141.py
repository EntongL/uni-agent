import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(
    x_ptr,
    out_ptr,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    out_base = out_ptr + row * n_cols

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    x = tl.load(base + col_offsets, mask=mask, other=float("-inf"))

    # Numerically stable softmax: subtract the row max.
    row_max = tl.max(x, axis=0)
    x_shifted = x - row_max
    x_exp = tl.exp(x_shifted)
    denom = tl.sum(x_exp, axis=0)
    y = x_exp / denom

    tl.store(out_base + col_offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_cols = x.shape[self.dim]
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        grid = (x.numel() // n_cols,)
        _softmax_row_kernel[grid](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
