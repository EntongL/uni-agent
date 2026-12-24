import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_leakyrelu_kernel(X, Y, n_elements, negative_slope, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x = tl.load(X + block_index, mask=block_mask)
    isnan = tl.math.isnan(x)
    xv = isnan.to(tl.float32)
    # LeakyReLU: max(x, 0) + negative_slope * min(x, 0)
    relu_x = tl.maximum(xv, 0.0)
    leak_x = tl.minimum(xv, 0.0)
    y = relu_x + negative_slope * leak_x
    tl.store(Y + block_index, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, leakiness):
        super().__init__()
        self.leakiness = leakiness

    def forward(self, x):
        y = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _isnan_leakyrelu_kernel[grid](x, y, n_elements, self.leakiness, BLOCK_SIZE=BLOCK_SIZE)
        return y
