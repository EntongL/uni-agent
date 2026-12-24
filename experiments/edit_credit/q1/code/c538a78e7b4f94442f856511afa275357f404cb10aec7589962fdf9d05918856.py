import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Mish(x) = x * tanh(softplus(x)) = x * tanh(log(1 + exp(x)))
    softplus = tl.log(1.0 + tl.exp(x))
    mish = x * tl.math.tanh(softplus)
    y = mish / 2.0
    # hardsigmoid(y) = clamp(0.2*y + 0.5, 0, 1)
    hs = y * 0.2 + 0.5
    hs = tl.minimum(tl.maximum(hs, 0.0), 1.0)
    tl.store(y_ptr + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
