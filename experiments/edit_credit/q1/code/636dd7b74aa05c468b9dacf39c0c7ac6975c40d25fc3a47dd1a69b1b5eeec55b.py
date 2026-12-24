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
    # Mish: x * tanh(softplus(x))
    neg = tl.exp(-x)
    softplus = tl.where(x > 0, x + tl.log(1.0 + neg), tl.log(1.0 + tl.exp(x)))
    tanh_sp = 2.0 / (1.0 + tl.exp(-2.0 * softplus)) - 1.0
    mish = x * tanh_sp
    h = mish / 2.0
    # hardsigmoid: clamp(0.2*h + 0.5, 0, 1)
    hs = 0.2 * h + 0.5
    hs = tl.maximum(tl.minimum(hs, 1.0), 0.0)
    tl.store(Y + offs, hs, mask=mask)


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
