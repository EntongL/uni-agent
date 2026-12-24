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
    # stable softplus: max(x,0) + ln(1 + exp(-|x|)); exp(-|x|) in (0,1] so no overflow
    ax = tl.abs(x)
    mz = tl.maximum(x, 0.0)
    sp = mz + tl.log(1.0 + tl.exp(-ax))
    y = sp * MULT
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
