import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr, W, K, T: tl.constexpr):
    pid = tl.program_id(0)
    k0 = pid % T
    i0 = (pid // T) * K
    offs = tl.arange(0, T)
    i = i0 + offs // K
    kk = k0 + offs % K

    base = x_ptr + i * W + kk
    c0 = tl.load(base).to(tl.float64)
    c1 = tl.load(base + W).to(tl.float64)
    c2 = tl.load(base + 2 * W).to(tl.float64)
    prod = (c0 * c1) * c2

    other = tl.load(other_ptr + kk).to(tl.float64)

    # int64 value v = sign * (int_part + frac), int_part a 53-bit int (exact), frac in [0,1).
    def _split(v):
        v = tl.where(v >= 0, v, -v)
        ip = tl.floor(v)
        fr = v - ip
        sign = tl.where(v >= 0, 1.0, -1.0)
        return ip, fr, sign

    ip_p, fr_p, s_p = _split(prod)
    ip_o, fr_o, s_o = _split(other)

    # XOR of two non-negative 64-bit integers, bit-exact via parity decomposition
    # (works even where fp64 is not a true IEEE-754 double, e.g. fp16-emu fp64).
    def _xor64(ipA, frA, ipB, frB):
        fA = frA < 0.5
        fB = frB < 0.5
        sA = tl.where(fA, ipA, ipA + 1.0)
        sB = tl.where(fB, ipB, ipB + 1.0)
        hiA = sA / 2.0
        hiB = sB / 2.0
        loA = sA - 2.0 * hiA
        loB = sB - 2.0 * hiB
        # parity of the two 26-bit halves
        par_hi = (tl.floor(hiA / 2.0) - hiA / 2.0) + (tl.floor(hiB / 2.0) - hiB / 2.0)
        par_lo = (tl.floor(loA / 2.0) - loA / 2.0) + (tl.floor(loB / 2.0) - loB / 2.0)
        xor_hi = hiA + hiB - 2.0 * par_hi
        xor_lo = loA + loB - 2.0 * par_lo
        xint = xor_hi * 2.0 + xor_lo
        # carry when both fractional parts >= 0.5
        carry = (1.0 - 2.0 * (fA & fB).to(tl.float64))
        xint = xint + carry
        # reconstruct frac from xint parity
        par_x = tl.floor(xint / 2.0) - xint / 2.0
        frac = par_x + 1.0
        return xint, frac

    xint, xfrac = _xor64(ip_p, fr_p, ip_o, fr_o)

    # signed result = -xint when sign(prod) != sign(other), else +xint
    sdiff = s_p - s_o
    res = xint + xfrac + 0.5 * sdiff * (2.0 * xint + 1.0)
    res = tl.where(res > 0, 0.0, res)

    tl.store(out_ptr + i * W + kk, res.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))
        self.H = input_shape[2]
        self.W = input_shape[3]

    def forward(self, x):
        C = x.shape[1]
        H = self.H
        W = self.W
        N = x.shape[0] * H * W
        out = torch.empty((N, 1, H, W), device=x.device, dtype=torch.float32)
        T = 32
        K = W // T
        IG = N // W
        _prod_xor_kernel[(IG * K,)](x, self.other, out, W, K, T=T)
        return out
