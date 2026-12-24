import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_remainder_kernel(x_ptr, out_ptr, n_elements, denominator, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # torch.remainder(x, d) = x - d * floor(x / d)
    r = x - denominator * tl.floor(x / denominator)
    y = tl.math.tanh(r)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, denominator):
        super().__init__()
        self.denominator = denominator

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_remainder_kernel[grid](x, out, n_elements, self.denominator, BLOCK_SIZE=BLOCK_SIZE)
        return out
