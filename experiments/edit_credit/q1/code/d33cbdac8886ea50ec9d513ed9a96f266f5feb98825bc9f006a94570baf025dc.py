import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_clamp_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(X + block_index, mask=block_mask)
    # exact GELU (nn.GELU default approximate='none'): 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2inv = 0.7071067811865476  # 1/sqrt(2)
    gx = 0.5 * x * (1.0 + tl.erf(x * sqrt2inv))
    # clamp to [0, 1]
    gx = tl.maximum(gx, 0.0)
    gx = tl.minimum(gx, 1.0)
    tl.store(Y + block_index, gx, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_clamp_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
