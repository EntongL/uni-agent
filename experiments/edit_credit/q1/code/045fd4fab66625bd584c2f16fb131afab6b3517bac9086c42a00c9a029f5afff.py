import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_relu_kernel(x_ptr, out_ptr, n_elements,
                      min_value, max_value,
                      BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    x_offset = block_offset + tl.arange(0, BLOCK_SIZE)
    x_mask = x_offset < n_elements
    x = tl.load(x_ptr + x_offset, mask=x_mask)
    y = tl.minimum(tl.maximum(x, min_value), max_value)
    y = tl.maximum(y, 0.0)
    tl.store(out_ptr + x_offset, y, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, max_value, min_value):
        super().__init__()
        self.max_value = max_value
        self.min_value = min_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clip_relu_kernel[grid](x, out, n_elements, self.min_value, self.max_value,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
