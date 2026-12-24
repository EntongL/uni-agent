import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clone_softmax_kernel(
    x_ptr, out_ptr,
    n_rows, n_cols,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    row_ptr = x_ptr + row * n_cols
    vals = tl.load(row_ptr + cols, mask=mask, other=float('-inf'))
    vals_max = tl.max(vals, axis=0)
    exp_vals = tl.exp(vals - vals_max)
    denom = tl.sum(exp_vals, axis=0)
    result = exp_vals / denom
    tl.store(out_ptr + row * n_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape[0], x.shape[1]
        BLOCK = triton.next_power_of_2(n_cols)
        _clone_softmax_kernel[(n_rows,)](
            x, out, n_rows, n_cols, BLOCK=BLOCK,
        )
        return out
