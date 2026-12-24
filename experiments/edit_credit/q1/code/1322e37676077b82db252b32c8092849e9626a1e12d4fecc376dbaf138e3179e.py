import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(X, OUT, N, SQRT_2PI, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    s = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    # F.gelu (default 'none' approximation); SQRT_2PI mirrors torch's fp32 sqrt(2/pi).
    out = 0.5 * s * (1.0 + tl.math.erf(s * SQRT_2PI))
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._sqrt_2pi = math.sqrt(2.0 / math.pi)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, N, self._sqrt_2pi, BLOCK_SIZE=BLOCK_SIZE)
        return out
