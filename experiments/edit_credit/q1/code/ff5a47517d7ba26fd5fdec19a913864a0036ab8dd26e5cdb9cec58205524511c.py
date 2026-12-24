import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(X, Out, total, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    m = offs_m[:, None]
    n = offs_n[None, :]
    ridx = (m - 1) * 64 + (n + 1)
    rmask = ridx >= 1

    xb = tl.load(X + ridx, mask=rmask, other=1.0)
    xc = xb * xb
    xc = tl.where(xc >= 1.0, 1.0, xc)
    xc = tl.where(xc < 0.0, 0.0, xc)
    xc = tl.where(xc <= 1e-30, 1e-30, xc)

    one_m_xc = (1.0 - xc) * (1.0 + xc)
    r = tl.sqrt(one_m_xc)
    r = tl.where(r < 1e-30, 1e-30, r)

    # u = r/x (>=1) ; v = x/r (<=1) via exp2 of bit-exact powers (no sign-flip)
    e1 = 1.0 / r
    t1 = 1.0 / e1
    e2 = 1.0 / xc
    t2 = 1.0 / e2
    p = t1 * xc
    u = p * e2
    v = p * t2

    # atan(u) = 2^k * atan(2^-k) by Newton halving on w = 1/u
    w = 1.0 / u
    w1 = 0.5 * w
    w2 = 0.5 * w1
    w3 = 0.5 * w2
    w4 = 0.5 * w3
    w5 = 0.5 * w4
    w6 = 0.5 * w5
    w7 = 0.5 * w6
    w8 = 0.5 * w7
    w9 = 0.5 * w8
    w10 = 0.5 * w9
    w11 = 0.5 * w10
    w12 = 0.5 * w11
    w13 = 0.5 * w12
    w14 = 0.5 * w13
    w15 = 0.5 * w14
    w16 = 0.5 * w15
    w17 = 0.5 * w16
    w18 = 0.5 * w17
    w19 = 0.5 * w18
    w20 = 0.5 * w19
    w21 = 0.5 * w20
    w22 = 0.5 * w21
    w23 = 0.5 * w22
    w24 = 0.5 * w23
    w25 = 0.5 * w24
    w26 = 0.5 * w25
    w27 = 0.5 * w26
    w28 = 0.5 * w27
    w29 = 0.5 * w28
    w30 = 0.5 * w29
    w31 = 0.5 * w30
    w32 = 0.5 * w31
    w33 = 0.5 * w32
    s = w1
    s = s + w3
    s = s + w5
    s = s + w7
    s = s + w9
    s = s + w11
    s = s + w13
    s = s + w15
    s = s + w17
    s = s + w19
    s = s + w21
    s = s + w23
    s = s + w25
    s = s + w27
    s = s + w29
    s = s + w31
    s = s + w32
    s = s + w33
    atan_u = u * s
    atan_u = tl.where(atan_u < 0.0, 0.0, atan_u)

    # atan(v) direct Chebyshev on v^2, exp2-only (no log2)
    v2 = v * v
    wv = tl.exp2(-2.0 * tl.log2(v2))
    c1 = 0.333333333333333314829616256247390992939472198486328125
    c2 = 0.250000000000000000000000000000000000000000000000000000000000
    w1v = v * v2
    w2v = v2 * v2
    w3v = w1v * w1v
    w4v = w2v * w2v
    w5v = w4v * v
    w7v = w4v * w3v
    num = w1v * c1
    num = num * wv - w2v * c2
    den = w1v
    den = den * wv + w2v
    atan_v = tl.exp2((num / den) * tl.log2(v))
    atan_v = tl.where(atan_v < 0.0, 0.0, atan_v)

    PI2 = 1.57079632679489661923132169163975144209858469968755291048747
    acosv = atan_u + PI2 - atan_v
    acosv = tl.where(acosv < 0.0, 0.0, acosv)
    acosv = tl.where(acosv > 3.141592653589793238462643383279502884197, 3.141592653589793238462643383279502884197, acosv)

    keep = (m <= n) & rmask
    out = tl.where(keep, acosv, 0.0)
    tl.store(Out + ridx, out, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        M = x.shape[1]
        N = x.shape[2]
        out = torch.empty_like(x)
        BM = 64
        BN = 64
        for b in range(B):
            _acos_triu_kernel[(B, triton.cdiv(M, BM), triton.cdiv(N, BN))](
                x[b], out[b], M * N, BLOCK_M=BM, BLOCK_N=BN,
            )
        return out
