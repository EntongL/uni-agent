import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_cos_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offs < n_elements
    x = tl.load(X + block_offs, mask=mask)
    x = tl.floor(x)
    y = tl.cos(x)
    tl.store(OUT + block_offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid0 = triton.cdiv(n_elements, BLOCK_SIZE)
        _floor_cos_kernel[(grid0, 1, 1)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
