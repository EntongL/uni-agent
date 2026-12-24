import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_cos_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_idx = tl.program_id(0)
    block_start = block_idx * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    x = tl.floor(x)
    y = tl.cos(x)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid0 = triton.cdiv(n_elements, BLOCK_SIZE)
        _floor_cos_kernel[(grid0, 1, 1)](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
