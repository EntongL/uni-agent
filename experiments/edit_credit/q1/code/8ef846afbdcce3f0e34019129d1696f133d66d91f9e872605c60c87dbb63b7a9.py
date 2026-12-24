import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_maximum_kernel(X, Y, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = block_offset + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + block_ptr, mask=block_mask)
    y = tl.load(Y + block_ptr, mask=block_mask)
    mx = tl.maximum(x, y)
    sig = tl.sigmoid(mx)
    out = mx * sig
    tl.store(OUT + block_ptr, out, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_maximum_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
