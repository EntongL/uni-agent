import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_precise(z):
    # exp(z) = exp2(n) * exp2(f) * (1 + f/2 + f^2/8 + f^3/48)
    # n = round(z / ln2), f = z - n*ln2 in [-0.35, 0.35].
    LN2 = 0.69314718055994530942
    LOG2E = 1.4426950408889634
    n = tl.floor(z / LN2 + 0.5)
    f = z - n * LN2
    t = f * f
    poly = 1.0 + f * (0.5 + f * (0.125 + f * (0.020833333333333333)))
    en = tl.exp2(n * LOG2E)
    ef = tl.exp2(f * LOG2E)
    return en * ef * poly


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

    # cos(p): p is near 1 (dominant softmax element).  Write p = 1 - d.
    # cos(1 - d) = cos(1)cos(d) + sin(1)sin(d), expanded to O(d^6).
    COS1 = 0.5403023058681397
    SIN1 = 0.8414709848078965
    d = 1.0 - p
    d2 = d * d
    d3 = d * d2
    d4 = d2 * d2
    d5 = d3 * d2
    d6 = d4 * d2
    # sin(d) = d - d^3/6 + d^5/120
    sd = d + d3 * (-1.0 / 6.0 + d2 * (1.0 / 120.0))
    # cos(d) = 1 - d^2/2 + d^4/24 - d^6/720
    cd = 1.0 + d2 * (-1.0 / 2.0 + d2 * (1.0 / 24.0 - d2 * (1.0 / 720.0)))
    c = COS1 * cd + SIN1 * sd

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
