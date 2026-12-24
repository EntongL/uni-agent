import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_tanh_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offs < n_elements
    x = tl.load(X + block_offs, mask=mask)
    lg2 = tl.log2(x)
    y = tl.math.tanh(lg2)
    tl.store(OUT + block_offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid_num = triton.cdiv(n_elements, BLOCK_SIZE)
        _log2_tanh_kernel[grid_num](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
