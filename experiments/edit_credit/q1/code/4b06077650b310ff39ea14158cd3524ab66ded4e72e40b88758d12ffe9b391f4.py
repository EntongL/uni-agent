import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_tanh_kernel(x_ptr, out_ptr, n,
                          BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n
    x = tl.load(x_ptr + cols, mask=mask, other=0.0)
    row_val = tl.load(x_ptr + row)
    out = tl.where(cols == row, row_val, x)
    tl.store(out_ptr + row * n + cols, tl.math.tanh(out), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        n = x.shape[0]
        out = torch.empty((n * n, n), device=x.device, dtype=x.dtype)
        BLOCK = max(16, triton.next_power_of_2(n))
        _meshgrid_tanh_kernel[(n,)](x, out, n, BLOCK=BLOCK)
        return out
