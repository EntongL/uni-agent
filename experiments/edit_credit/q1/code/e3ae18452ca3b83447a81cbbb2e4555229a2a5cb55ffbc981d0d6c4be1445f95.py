import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    x_ptr,
    out_ptr,
    stride_row,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * stride_row

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(base + offs, mask=mask, other=float("-inf"))

    x_max = tl.max(x, axis=0)
    x_max = tl.where(x_max == float("-inf"), 0.0, x_max)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    y = e / s

    tl.store(out_ptr + row * stride_row + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        dim = self.input_shape
        x = x.contiguous()
        out = torch.empty_like(x)

        ndim = x.dim()
        if ndim == 0:
            out.copy_(x)
            return out

        if dim < 0:
            dim = ndim + dim

        shape = x.shape
        n_cols = shape[dim]
        if ndim > 2:
            n_cols = x.numel() // shape[dim]
        n_rows = x.numel() // n_cols

        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _softmax_kernel[(n_rows,)](
            x, out, n_cols, n_cols, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
