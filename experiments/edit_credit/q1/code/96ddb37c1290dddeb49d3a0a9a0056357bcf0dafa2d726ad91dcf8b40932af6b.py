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
    xv = tl.load(x_ptr + cols, mask=mask, other=0.0)
    row_val = tl.load(x_ptr + row)
    # ij meshgrid: out[i, j] = (x[i], x[j]); reshape to (n*n, 2)
    tl.store(out_ptr + (row * n + cols) * 2 + 0, tl.math.tanh(row_val), mask=mask)
    tl.store(out_ptr + (row * n + cols) * 2 + 1, tl.math.tanh(xv), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        n = x.shape[0]
        out = torch.empty((n * n, 2), device=x.device, dtype=x.dtype)
        BLOCK = max(16, triton.next_power_of_2(n))
        _meshgrid_tanh_kernel[(n,)](x, out, n, BLOCK=BLOCK)
        return out
