import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf(z):
    # erf via Abramowitz & Stegun 7.1.26, |err| < 1.5e-7 (sufficient vs rtol~1e-4)
    sign = tl.where(z < 0.0, -1.0, 1.0)
    az = tl.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    p = 1.0
    p = p + 0.254829592 * t
    p = p + (-0.284496338) * t * t
    p = p + 1.421413741 * t * t * t
    p = p + (-1.453152027) * t * t * t * t
    p = p + 1.061405429 * t * t * t * t * t
    p = p * t
    e = 1.0 - p * tl.exp(-(az * az))
    return sign * e


@triton.jit
def _pow_gelu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    sq = x * x
    SQRT2 = tl.sqrt(2.0)
    z = sq / SQRT2
    erf = _erf(z)
    gelu = 0.5 * sq * (1.0 + erf)
    tl.store(Y + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
