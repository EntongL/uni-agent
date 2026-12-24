import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_mul_kernel(X, Y, M, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # softplus(x) = log(1 + exp(x)), numerically stable form: max(x,0) - log1p(exp(-|x|))
    mx = tl.maximum(x, 0.0)
    ax = tl.abs(x)
    sp = mx - tl.log(1.0 + tl.exp(-ax))
    y = sp * M
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_mul_kernel[grid](x, y, self.multiplier, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
