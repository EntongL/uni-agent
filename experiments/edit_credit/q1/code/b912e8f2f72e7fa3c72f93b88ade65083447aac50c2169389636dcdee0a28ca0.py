import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _acos_log_softmax_kernel(x_ptr, out_ptr, n_cols, stride_row,
                             BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * stride_row + offs, mask=mask)
    a = libdevice.acos(x)
    a = tl.where(mask, a, float('-inf'))
    amax = tl.max(a, axis=0)
    e = tl.exp(a - amax)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    out = tl.log(e / s)
    tl.store(out_ptr + row * stride_row + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if self.dim == 1:
            n_rows, n_cols = x.shape
            BLOCK = triton.next_power_of_2(n_cols)
            _acos_log_softmax_kernel[(n_rows,)](
                x, out, n_cols, n_cols, BLOCK=BLOCK,
            )
        else:
            n_cols, n_rows = x.shape
            BLOCK = triton.next_power_of_2(n_rows)
            _acos_log_softmax_kernel[(n_cols,)](
                x, out, n_rows, n_rows, BLOCK=BLOCK,
            )
        return out
