import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offs < n_elements
    x = tl.load(X + block_offs, mask=block_mask)
    # softplus(x) = log(1 + exp(x)), numerically stable form
    sp_small = tl.log(1.0 + tl.exp(x))
    res = tl.where(x > 20.0, x, sp_small)
    tl.store(Y + block_offs, res, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = torch.detach(x)
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
