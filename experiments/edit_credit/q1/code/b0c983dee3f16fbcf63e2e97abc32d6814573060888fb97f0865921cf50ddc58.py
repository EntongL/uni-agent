import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    sig = tl.sigmoid(x)
    mish = x * sig
    h = mish * 0.5
    # hardsigmoid: linear slope 0.2 intercept 0.5, hard-saturated to [0, 1]
    out = h * 0.2 + 0.5
    out = tl.maximum(tl.minimum(out, 1.0), 0.0)
    tl.store(Y + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
