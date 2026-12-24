import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    # softplus(x) = log(1 + exp(x)), numerically stable
    # For large x, exp(x) overflows, so use the stable form.
    # softplus(x) = max(x, 0) + log1p(exp(-abs(x)))
    ax = tl.abs(x)
    res = tl.maximum(x, 0) + tl.log(1 + tl.exp(-ax))
    # torch softplus uses threshold=20: for x > 20 returns x
    # stable form already matches numerically; keep explicit clamp for parity
    res = tl.where(x > 20, x, res)
    tl.store(Y + block_offset, res, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = torch.detach(x)
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
