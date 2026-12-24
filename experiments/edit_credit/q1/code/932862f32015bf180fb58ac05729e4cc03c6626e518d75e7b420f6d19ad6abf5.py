import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_where_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    mask = offset + tl.arange(0, BLOCK_SIZE) < n_elements
    x = tl.load(x_ptr + offset + tl.arange(0, BLOCK_SIZE), mask=mask)
    y = tl.math.tanh(x)
    result = tl.where(y >= 0, y, 0.0)
    tl.store(out_ptr + offset + tl.arange(0, BLOCK_SIZE), result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _tanh_where_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
