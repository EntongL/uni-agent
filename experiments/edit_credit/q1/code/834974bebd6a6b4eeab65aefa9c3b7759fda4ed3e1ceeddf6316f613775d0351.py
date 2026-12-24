import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softplus_mul_kernel(x_ptr, out_ptr, multiplier, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # softplus(x) = log(1 + exp(x)); numerically stable form = x + log1p(exp(-x))
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    res = sp * multiplier
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_mul_kernel[grid](x, out, self.multiplier, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
