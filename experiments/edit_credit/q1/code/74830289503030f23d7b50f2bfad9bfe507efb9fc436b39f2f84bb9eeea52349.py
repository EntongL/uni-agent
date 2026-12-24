import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_relu_kernel(x_ptr, out_ptr, threshold, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + block_mask, mask=block_mask < n_elements)
    mask = x >= threshold
    masked_x = mask.to(tl.float32) * x
    y = tl.maximum(masked_x, 0.0)  # relu
    tl.store(out_ptr + block_mask, y, mask=block_mask < n_elements)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid_c = triton.cdiv(n_elements, BLOCK_SIZE)
        _ge_relu_kernel[(grid_c,)](x, out, self.threshold, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
