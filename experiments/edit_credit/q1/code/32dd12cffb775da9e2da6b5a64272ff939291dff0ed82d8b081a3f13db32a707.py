import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sigmoid_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    vals = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float('inf'))
    m = tl.min(vals)
    result = tl.sigmoid(m)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        n_cols = x.shape[1]
        BLOCK = triton.next_power_of_2(n_cols)
        _min_sigmoid_kernel[(x.shape[0],)](x, out, n_cols, BLOCK=BLOCK)
        return out
