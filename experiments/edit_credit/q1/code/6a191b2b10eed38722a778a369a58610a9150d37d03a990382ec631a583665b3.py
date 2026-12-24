import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_1d_kernel(
    in_ptr,
    out_ptr,
    n_rows,
    row_stride,
    col_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = in_ptr + row * row_stride
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(base + offs * col_stride, mask=mask, other=float("-inf"))

    x_max = tl.max(x, axis=0)
    x_max = tl.where(tl.isinf(x_max), 0.0, x_max)
    x_sub = tl.where(mask, x - x_max, float("-inf"))
    x_exp = tl.exp(x_sub)
    x_exp = tl.where(mask, x_exp, 0.0)
    x_sum = tl.sum(x_exp, axis=0)
    x_out = x_exp / x_sum

    out_base = out_ptr + row * row_stride
    tl.store(out_base + offs * col_stride, x_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim=1):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows = x.size(0)
        n_cols = x.size(1)
        row_stride = x.stride(0)
        col_stride = x.stride(1)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _softmax_1d_kernel[(n_rows,)](
            x,
            out,
            n_rows,
            row_stride,
            col_stride,
            n_cols,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
