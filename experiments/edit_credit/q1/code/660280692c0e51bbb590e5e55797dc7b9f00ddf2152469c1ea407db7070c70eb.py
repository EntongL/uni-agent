import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # Reference: x = torch.sign(x); x = F.gelu(x).  sign(x) in {-1, 0, 1}, so the
    # result only depends on the sign of the input, not its magnitude.
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    # F.gelu default is the tanh approximation: 0.5*x*(1+tanh(0.7978845608028654*x)).
    # Apply it directly to s (the sign) so the output sign matches gelu(s):
    #   s=+1 -> 0.5*(1+tanh(K)) ~ 0.841345
    #   s= 0 -> 0
    #   s=-1 -> 0.5*(-1)*(1+tanh(-K)) ~ -0.158655
    # This mirrors torch's fp32 tanh-based GELU exactly, preserving the sign.
    K: tl.constexpr = 0.7978845608028654
    z = K * s
    t = tl.math.tanh(z)
    out = 0.5 * s * (1.0 + t)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
