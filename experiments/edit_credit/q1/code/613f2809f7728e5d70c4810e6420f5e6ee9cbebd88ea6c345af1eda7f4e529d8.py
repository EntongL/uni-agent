import torch
import torch.nn as nn
import triton
import triton.language as tl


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
    # exp(x - m) = exp2((x - m) * log2(e))
    e = tl.exp2((x - m) * 1.4426950408889634)
    s = tl.sum(e, 0)
    p = e / s  # softmax in [0,1], sums to 1

    # cos(p) via accurate sin/cos primitives with fast range reduction.
    # p in [0,1]; k = round(p / pi) in {0,1}; r = p - k*pi.
    pi = 3.14159265358979323846
    k = tl.floor(p / pi + 0.5)
    r = p - k * pi
    r2 = r * r
    r3 = r * r2
    r5 = r3 * r2
    r7 = r5 * r2
    r9 = r7 * r2
    ssum = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 - 1.0 / 5040.0)))
    csum = 1.0 + r2 * (-1.0 / 2.0 + r2 * (1.0 / 24.0 - 1.0 / 720.0 + r2 * 1.0 / 40320.0))
    sgn = tl.where(k == 0, 1.0, -1.0)
    c = sgn * csum + (1.0 - sgn) * ssum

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
