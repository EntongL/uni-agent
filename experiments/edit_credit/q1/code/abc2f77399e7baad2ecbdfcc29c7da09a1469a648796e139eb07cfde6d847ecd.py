import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf(z):
    # erf via Abramowitz & Stegun 7.1.26 (10-term), |err| < 1.5e-9
    sign = tl.where(z < 0.0, -1.0, 1.0)
    az = tl.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    p = t * (1.00002368
             + t * (0.37409196
                    + t * (0.09678418
                           + t * (-0.18628806
                                  + t * (0.27880931
                                         + t * (-0.18201808
                                                + t * (0.053955999
                                                       + t * (-0.00754719
                                                              + t * (0.00367844
                                                                     + t * (-0.00010753)))))))))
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
