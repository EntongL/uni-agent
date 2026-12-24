import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_clamp_min_kernel(X, Y, clamp_min_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # tanh via exp
    ex = tl.exp(2.0 * x)
    tanh_x = (ex - 1.0) / (ex + 1.0)
    res = tl.maximum(tanh_x, clamp_min_value)
    tl.store(Y + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, clamp_min_value):
        super().__init__()
        self.input_size = input_size
        self.clamp_min_value = clamp_min_value

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_clamp_min_kernel[grid](x, y, self.clamp_min_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
