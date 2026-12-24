import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_half_hardsigmoid_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)

    # Mish: x * tanh(softplus(x)) == x * (1 - 2/(1 + exp(2x) + 1))
    # softplus(x) = log(1 + exp(x)); tanh(softplus) = 1 - 2/(1 + exp(2*softplus))
    # tanh(softplus(x)) = 1 - 2 / (1 + exp(2*softplus(x)))
    # softplus(x) = log(1 + exp(x))
    # Use identity: x * tanh(softplus(x)); softplus(x) = x + log1p(exp(-x)) for stability
    # tanh(softplus(x)) = 1 - 2 / (1 + exp(2 * softplus(x)))
    eps = tl.exp(2.0 * (x + tl.log(1.0 + tl.exp(-x))))
    t = 1.0 - 2.0 / (1.0 + eps)
    mish = x * t

    # hardsigmoid(x/2) with slope 0.25, min 0, max 1
    y = mish / 2.0
    y = y * 0.25 + 0.5
    y = tl.maximum(tl.minimum(y, 1.0), 0.0)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_half_hardsigmoid_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
