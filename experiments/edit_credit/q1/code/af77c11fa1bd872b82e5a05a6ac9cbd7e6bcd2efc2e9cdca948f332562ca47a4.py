import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_clamp_min_kernel(x_ptr, out_ptr, clamp_min_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.math.tanh(x)
    y = tl.maximum(y, clamp_min_value)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, clamp_min_value):
        super().__init__()
        self.input_size = input_size
        self.clamp_min_value = clamp_min_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_clamp_min_kernel[grid](x, out, self.clamp_min_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
