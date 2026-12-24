import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sqrt_clamp_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # tanh via exp
    ex = tl.exp(2.0 * x)
    tanh_x = (ex - 1.0) / (ex + 1.0)
    clamped = tl.maximum(tanh_x, 0.0)
    y = tl.sqrt(clamped)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_sqrt_clamp_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
