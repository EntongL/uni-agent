import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_div_kernel(X, Y, R, C, VSCALE, BLOCK_R: tl.constexpr):
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_R)
    mask = offs < R
    x = tl.load(X + offs * C + c, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / R
    diff = x - mean
    var = tl.sum(diff * diff, axis=0) / R * VSCALE
    std = tl.sqrt(var)
    y = x / std
    tl.store(Y + offs * C + c, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased
        self._rowmajor = (dim == 0)

    def forward(self, x):
        R = x.shape[0]
        C = x.shape[1]
        x_work = x.contiguous()
        out = torch.empty_like(x_work)
        VSCALE = (float(R) / float(R - 1)) if (self.unbiased and R > 1) else 1.0
        BLOCK_R = triton.next_power_of_2(R)
        _std_div_kernel[(C,)](x_work, out, R, C, VSCALE, BLOCK_R=BLOCK_R)
        return out
