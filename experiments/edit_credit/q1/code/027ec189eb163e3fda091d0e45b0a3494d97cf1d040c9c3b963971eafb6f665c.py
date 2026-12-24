import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_silu_kernel(X1, X2, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    a = tl.load(X1 + block_off, mask=block_mask)
    b = tl.load(X2 + block_off, mask=block_mask)
    m = tl.minimum(a, b)
    silu = m * tl.sigmoid(m)
    tl.store(OUT + block_off, silu, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        out = torch.empty_like(x1)
        n_elements = x1.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_silu_kernel[grid](x1, x2, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
