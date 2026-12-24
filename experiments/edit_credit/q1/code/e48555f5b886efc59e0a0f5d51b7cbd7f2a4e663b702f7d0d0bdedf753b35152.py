import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_precise(z):
    # exp(z) = 2^(n / ln2) * exp2(frac) * (1 + f/2 + f^2/8 + f^3/48)
    # n = round(z / ln2), f = z - n*ln2 in [-0.35,0.35].
    LN2 = 0.69314718055994530942
    n = tl.floor(z / LN2 + 0.5)
    f = z - n * LN2
    t = f * f
    poly = 1.0 + f * (0.5 + f * (0.125 + f * (0.020833333333333333)))
    # 2^(n/LN2) = exp2(n * log2(e)); n*log2(e) is an exact integer.
    e2 = tl.exp2(n * 1.4426950408889634)
    efrac = tl.exp2(f * 1.4426950408889634)
    return e2 * efrac * poly


@triton.jit
def _softmax_cos_kernel(X, Out,
                        M, N,
                        BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x = x.to(tl.float32)

    m = tl.max(x, 0)
    e = _exp_precise(x - m)
    s = tl.sum(e, 0)
    p = e / s  # softmax in [0,1]

    # cos(p) via range reduction to [-pi/2, pi/2] plus short Taylor series.
    # p in [0,1] -> q = p - pi/2 in [-pi/2, pi/2 - 1]; |q| < pi/2.
    pi2 = 1.57079632679489661923
    q = p - pi2
    q2 = q * q
    ssum = q * (1.0 + q2 * (-1.0 / 6.0 + q2 * (1.0 / 120.0 - 1.0 / 5040.0)))
    csum = 1.0 + q2 * (-1.0 / 2.0 + q2 * (1.0 / 24.0 - 1.0 / 720.0 + q2 * 1.0 / 40320.0))
    c = ssum + csum  # cos(p) = cos(p - pi/2) = sin(q)

    tl.store(Out + row * N + offs, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 3:
            B, H, W = x.shape
            M = B * H
            N = W
        elif x.dim() == 2:
            M = x.shape[0]
            N = x.shape[1]
        else:
            M = x.numel() // x.shape[-1]
            N = x.shape[-1]
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_cos_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
