import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra.cann.libdevice import acos as tl_acos


@triton.jit
def _acos_log_softmax_kernel(x_ptr, out_ptr, num_rows, num_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < num_cols
    x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=0.0)
    # acos in [-1, 1]; clamp input to the valid domain to be safe.
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    a = tl_acos(x)
    a = tl.where(mask, a, float('-inf'))
    a_max = tl.max(a, axis=0)
    shifted = a - a_max
    exp = tl.math.exp(shifted)
    exp = tl.where(mask, exp, 0.0)
    denom = tl.sum(exp, axis=0)
    result = tl.math.log(exp / denom)
    tl.store(out_ptr + row * num_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        num_rows = x.shape[0]
        num_cols = x.shape[1]
        BLOCK = triton.next_power_of_2(num_cols)
        _acos_log_softmax_kernel[(num_rows,)](
            x, out, num_rows, num_cols, BLOCK=BLOCK
        )
        return out
