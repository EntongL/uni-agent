import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_min_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(X + block_index, mask=block_mask)
    x = tl.maximum(x, 0.0)          # ReLU6 lower clamp (ReLU part)
    x = tl.minimum(x, 6.0)          # ReLU6 upper clamp + torch.minimum(x, 6.0)
    tl.store(OUT + block_index, x, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _relu6_min_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
