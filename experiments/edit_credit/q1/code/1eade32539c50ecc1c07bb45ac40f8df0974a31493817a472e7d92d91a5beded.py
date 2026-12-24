import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # Mish(x) = x * sigmoid(x)
    sigmoid_x = tl.sigmoid(x)
    mish = x * sigmoid_x
    h = mish / 2.0
    # F.hardsigmoid default: slope=1/6, minmax=3
    # out = clamp(slope*(clamp(x,-minmax,minmax) - 0) + 0.5, 0, 1)
    #     = clamp(x/6 + 0.5, 0, 1)  with x clamped to [-3,3]
    h = tl.maximum(h, -3.0)
    h = tl.minimum(h, 3.0)
    h = h / 6.0 + 0.5
    h = tl.maximum(h, 0.0)
    h = tl.minimum(h, 1.0)
    tl.store(Y + offs, h, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
