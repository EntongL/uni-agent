import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.language.extra.cann as cann


@triton.jit
def _acos_log_softmax_kernel(X, Out, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(X + row * n_cols + offs, mask=mask, other=0.0)
    a = cann.libdevice.acos(x)
    a = tl.where(mask, a, float('-inf'))
    amax = tl.max(a, axis=0)
    exp = tl.exp(a - amax)
    exp = tl.where(mask, exp, 0.0)
    ssum = tl.sum(exp, axis=0)
    out = tl.log(exp) - tl.log(ssum)
    out = tl.where(mask, out, 0.0)
    tl.store(Out + row * n_cols + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        n_cols = x.shape[self.dim]
        BLOCK = triton.next_power_of_2(n_cols)
        _acos_log_softmax_kernel[(x.shape[0],)](
            x, out, n_cols, BLOCK=BLOCK
        )
        return out
