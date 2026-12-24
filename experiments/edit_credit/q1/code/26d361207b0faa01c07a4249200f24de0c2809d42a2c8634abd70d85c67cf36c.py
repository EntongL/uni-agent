import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_softplus_kernel(X, Y, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    s = tl.sqrt(x)
    # stable softplus: log(1 + exp(s)) = max(s, 0) + log(1 + exp(-|s|))
    sp = tl.maximum(s, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(s)))
    tl.store(Y + offsets, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _sqrt_softplus_kernel[(grid,)](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
