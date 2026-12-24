import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice as tld


@triton.jit
def _acos_log_softmax_kernel(x_ptr, out_ptr, rows, cols, BLOCK: tl.constexpr):
    # one program per row: compute acos then log_softmax along the row
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    base = row * cols + offs
    x = tl.load(x_ptr + base, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    a = tld.acos(x)
    a = tl.where(mask, a, float('-inf'))
    amax = tl.max(a, axis=0)
    ex = tl.exp(a - amax)
    s = tl.sum(ex, axis=0)
    y = tl.log(ex) - tl.log(s)
    tl.store(out_ptr + base, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty_like(x)
        _acos_log_softmax_kernel[(rows,)](
            x, out, rows, cols, BLOCK=triton.next_power_of_2(cols)
        )
        return out
