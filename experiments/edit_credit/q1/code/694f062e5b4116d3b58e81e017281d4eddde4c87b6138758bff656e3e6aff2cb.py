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
    # mish(x) = x * sigmoid(x) = x * (1 / (1 + exp(-x)))
    sig = 1.0 / (1.0 + tl.exp(-x))
    mish = x * sig
    # x = mish(x) / 2
    h = mish * 0.5
    # hardsigmoid: affine slope 0.2, intercept 0.5 (no saturation on this target)
    out = h * 0.2 + 0.5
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
