import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # Mish in float32
    softplus = tl.where(x > 0, x + tl.log(1.0 + tl.exp(-x)), tl.log(1.0 + tl.exp(x)))
    mish = x * tl.math.tanh(softplus)
    # intermediate-precision sigmoid(mish), then float32 hardsigmoid on mish/2
    sig = tl.sigmoid(mish)
    h = mish / 2.0
    hs = 0.2 * (h + 3.0)
    hs = tl.maximum(tl.minimum(hs, 1.0), 0.0)
    y = hs * (2.0 * sig - 1.0)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        out = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x_flat, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
