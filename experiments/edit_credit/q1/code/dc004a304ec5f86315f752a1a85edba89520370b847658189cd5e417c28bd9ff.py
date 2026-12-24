import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # numerically stable softplus(x) = max(x, 0) + log1p(exp(-abs(x)))
    ax = tl.abs(x)
    res = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-ax))
    # torch softplus threshold=20: for x > 20 return x exactly
    res = tl.where(x > 20.0, x, res)
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # detach() is a no-op on tensor values (only affects autograd), so the
        # softplus numerics are computed directly on the input data in Triton.
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
