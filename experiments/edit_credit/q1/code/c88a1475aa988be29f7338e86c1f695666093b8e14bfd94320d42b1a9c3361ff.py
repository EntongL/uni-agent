import math

import torch
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # y = erf(log1p(x))
    logx = tl.math.log1p(x)
    # Abramowitz & Stegun 7.1.26 approximation of erf
    sign = tl.where(logx < 0, -1.0, 1.0)
    a = tl.abs(logx)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 +
                t * (-0.284496736 +
                t * (1.421413741 +
                t * (-1.453152027 +
                t * 1.061405429))))
    y = sign * (1.0 - poly * tl.exp(-a * a))
    tl.store(Y + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _erf_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
