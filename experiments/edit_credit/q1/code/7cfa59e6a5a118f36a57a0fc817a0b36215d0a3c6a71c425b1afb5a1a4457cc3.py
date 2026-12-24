import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_softplus_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offs < n_elements
    x = tl.load(X + block_offs, mask=mask)
    r = tl.sqrt(x)
    # stable softplus(beta=1, threshold=20): t -> log(1 + exp(-t)) + max(t, 0)
    neg_exp = tl.exp(-r)
    r_safe = tl.where(r >= 20.0, r, tl.log(1.0 + neg_exp) + tl.maximum(r, 0.0))
    tl.store(Y + block_offs, r_safe, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _sqrt_softplus_kernel[(grid,)](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
