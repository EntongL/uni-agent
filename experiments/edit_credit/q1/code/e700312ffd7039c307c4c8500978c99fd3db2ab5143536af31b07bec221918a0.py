import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_min_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # numerically stable softplus(x) = max(x,0) + log1p(exp(-abs(x)))
    # log1p(y) == log(1+y); y = exp(-abs(x)) <= 1 so 1+y in [1,2], no overflow
    ax = tl.abs(x)
    e = tl.exp(-ax)
    log1p = tl.log(1.0 + e)
    mx = tl.maximum(x, 0.0)
    s = mx + log1p
    # min(s, 1.0)
    s = tl.minimum(s, 1.0)
    # * 0.5
    s = s * 0.5
    # min(s, 1.0)
    s = tl.minimum(s, 1.0)
    # * 2.0
    s = s * 2.0
    tl.store(out_ptr + offs, s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.input_size = input_size
        self.expansion_factor = expansion_factor

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _softplus_min_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
