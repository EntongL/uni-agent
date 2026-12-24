import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_tanh_kernel(
    x_ptr,
    out_ptr,
    n,
):
    # out has shape (n*n, 2). For output row i:
    #   col0 = tanh(x[i // n]), col1 = tanh(x[i % n])
    i = tl.program_id(0)
    row = i // n
    col = i % n
    a = tl.load(x_ptr + row)
    b = tl.load(x_ptr + col)
    out_row = i * 2
    tl.store(out_ptr + out_row, tl.math.tanh(a))
    tl.store(out_ptr + out_row + 1, tl.math.tanh(b))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        n = x.shape[0]
        out = torch.empty((n * n, 2), device=x.device, dtype=x.dtype)
        _meshgrid_stack_tanh_kernel[(n * n,)](x, out, n)
        return out
