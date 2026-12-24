import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(
    x_ptr, out_ptr, n_cols,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col_off = tl.arange(0, BLOCK)
    mask = col_off < n_cols
    row_ptr = x_ptr + row * n_cols
    x = tl.load(row_ptr + col_off, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    out = exp / tl.sum(exp, axis=0)
    tl.store(out_ptr + row * n_cols + col_off, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.dim = input_shape

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty_like(x)
        n_cols = shape[self.dim]
        n_rows = x.numel() // n_cols
        BLOCK = triton.next_power_of_2(n_cols)
        _softmax_row_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK)
        return out
