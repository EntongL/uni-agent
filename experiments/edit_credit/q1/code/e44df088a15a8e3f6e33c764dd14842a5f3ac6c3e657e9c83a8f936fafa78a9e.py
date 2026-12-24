import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_relu_kernel(X, OUT, threshold, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset + tl.arange(0, BLOCK_SIZE) < n_elements
    x = tl.load(X + block_offset + tl.arange(0, BLOCK_SIZE), mask=block_mask)
    mask = x >= threshold
    y = tl.where(mask, x, 0.0)
    y = tl.maximum(y, 0.0)
    tl.store(OUT + block_offset + tl.arange(0, BLOCK_SIZE), y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_relu_kernel[grid](x, out, self.threshold, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
