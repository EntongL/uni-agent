import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    # Mish: x * tanh(softplus(x)), softplus(x) = log(1 + exp(x))
    # tanh(z) = (exp(2z) - 1) / (exp(2z) + 1); with z = log(1+e^x), exp(2z) = (1+e^x)^2
    t = 1.0 + tl.exp(x)
    t2 = t * t
    mish = x * (t2 - 1.0) / (t2 + 1.0)
    h = mish / 2.0
    # hardsigmoid: clamp(0.2 * x + 0.5, 0, 1)
    hs = 0.2 * h + 0.5
    hs = tl.minimum(tl.maximum(hs, 0.0), 1.0)
    tl.store(Y + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
