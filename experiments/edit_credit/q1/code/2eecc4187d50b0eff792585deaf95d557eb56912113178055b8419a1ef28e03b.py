import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_row_kernel(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    base = x_ptr + row * n_cols
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    out = e / s
    tl.store(out_ptr + row * n_cols + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        dim = self.input_shape
        if x.dim() == 2:
            n_rows, n_cols = x.shape
            BLOCK_SIZE = triton.next_power_of_2(n_cols)
            _softmax_row_kernel[(n_rows,)](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        else:
            # General fallback: run softmax over the chosen dim with a
            # flattened view so the row kernel still applies.
            orig_shape = x.shape
            if dim < 0:
                dim = x.dim() + dim
            leading = 1
            for i in range(dim):
                leading *= orig_shape[i]
            row_len = 1
            for i in range(dim + 1, x.dim()):
                row_len *= orig_shape[i]
            x2 = x.reshape(leading, row_len)
            out2 = out.reshape(leading, row_len)
            BLOCK_SIZE = triton.next_power_of_2(row_len)
            _softmax_row_kernel[(leading,)](x2, out2, row_len, BLOCK_SIZE=BLOCK_SIZE)
        return out
