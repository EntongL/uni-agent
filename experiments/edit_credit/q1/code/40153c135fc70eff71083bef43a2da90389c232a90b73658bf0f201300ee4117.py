import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softplus_mul_kernel(X, OUT, MULT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # softplus stable: max(x,0) - logaddexp(0, -x)  => use log(1+exp(x)) with stability
    # softplus(x) = log(1 + exp(x)); numerically: where x > 20 use x else log(1+exp(x))
    # use: tl.math.log1p(tl.exp(x)) but guard overflow
    xx = tl.where(x > 20.0, x, tl.math.log1p(tl.exp(x)))
    y = xx * MULT
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        nprog = triton.cdiv(n_elements, BLOCK_SIZE)
        _softplus_mul_kernel[(nprog,)](x, out, self.multiplier, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
