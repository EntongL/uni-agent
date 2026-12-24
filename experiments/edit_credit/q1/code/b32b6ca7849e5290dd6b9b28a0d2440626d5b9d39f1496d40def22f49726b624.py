import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # Mish: x * softplus(x) where softplus(x) = log(1 + exp(x))
    softplus = tl.log(1.0 + tl.exp(x))
    mish = x * softplus
    # x / 2.0
    half = mish / 2.0
    # F.hardsigmoid default: clamp(1/6*x + 0.5, 0, 1)
    hs = (half / 6.0) + 0.5
    hs = tl.maximum(0.0, tl.minimum(1.0, hs))
    tl.store(y_ptr + offsets, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
