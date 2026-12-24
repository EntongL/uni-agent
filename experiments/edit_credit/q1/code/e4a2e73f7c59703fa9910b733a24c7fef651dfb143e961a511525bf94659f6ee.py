import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # Mish(x) = x * tanh(softplus(x)) = x * tanh(log(1 + exp(x)))
    sp = tl.log(1.0 + tl.exp(x))
    # tanh(u) = (e^u - e^-u)/(e^u + e^-u) = (1 - e^-2u)/(1 + e^-2u), no cancellation
    t = tl.exp(-2.0 * sp)
    mish = x * (1.0 - t) / (1.0 + t)
    # x = mish / 2.0, then hardsigmoid(x) = clamp(0.2*(mish/2.0) + 0.5, 0, 1)
    # = clamp(0.1*mish + 0.5, 0, 1)
    y = 0.1 * mish + 0.5
    y = tl.maximum(y, 0.0)
    y = tl.minimum(y, 1.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
