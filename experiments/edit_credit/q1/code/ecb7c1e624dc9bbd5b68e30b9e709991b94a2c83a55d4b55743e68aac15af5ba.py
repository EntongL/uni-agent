import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_tanh_approx(x):
    # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # sqrt(2/pi) = 0.7978845608028654
    # 0.044715 * sqrt(2/pi) = 0.035677408136361496
    z = 0.7978845608028654 * x + 0.035677408136361496 * x * x * x
    # tanh via exp2 to avoid libdevice tanh availability issues
    # tanh(z) = 1 - 2 / (exp(2z) + 1)
    ez = tl.exp(2.0 * z)
    t = 1.0 - 2.0 / (ez + 1.0)
    return 0.5 * x * (1.0 + t)


@triton.jit
def _pow2_gelu_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x2 = x * x
    y = _gelu_tanh_approx(x2)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x = x.reshape(-1)
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow2_gelu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
