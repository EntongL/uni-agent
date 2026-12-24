import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _xor_kernel(prod_ptr, other_ptr, out_ptr, W, K, T: tl.constexpr):
    pid = tl.program_id(0)
    k0 = pid % T
    i0 = (pid // T) * K
    offs = tl.arange(0, T)
    i = i0 + offs // K
    kk = k0 + offs % K

    prod = tl.load(prod_ptr + i * W + kk)
    other = tl.load(other_ptr + kk)

    # fp32 -> (sign, int_part(53-bit), frac). int_part is exact in fp32 when frac in {0, 0.5}.
    prod_abs = tl.where(prod >= 0, prod, -prod)
    ip_p = tl.floor(prod_abs)
    fr_p = prod_abs - ip_p
    s_p = tl.where(prod >= 0, 1.0, -1.0)

    other_abs = tl.where(other >= 0, other, -other)
    ip_o = tl.floor(other_abs)
    fr_o = other_abs - ip_o
    s_o = tl.where(other >= 0, 1.0, -1.0)

    # Split each non-negative int into 16-bit blocks; XOR each block exactly in fp32.
    # hi1(16b) lo1(16b) hi0(16b) = 48 bits, the maximum exactly recoverable from fp32.
    p1 = tl.floor(ip_p / 65536.0)
    p0 = ip_p - 65536.0 * p1
    p_hi1 = tl.floor(p1 / 65536.0)
    p_lo1 = p1 - 65536.0 * p_hi1
    p_hi0 = tl.floor(p0 / 65536.0)

    o1 = tl.floor(ip_o / 65536.0)
    o0 = ip_o - 65536.0 * o1
    o_hi1 = tl.floor(o1 / 65536.0)
    o_lo1 = o1 - 65536.0 * o_hi1
    o_hi0 = tl.floor(o0 / 65536.0)

    # exact per-block XOR: for a,b in [0,65535], par = 1 iff both odd, x = a+b-2*par
    par_h = (tl.floor(p_hi1 / 2.0) - p_hi1 / 2.0) + (tl.floor(o_hi1 / 2.0) - o_hi1 / 2.0)
    x_hi1 = p_hi1 + o_hi1 - 2.0 * par_h
    par_l = (tl.floor(p_lo1 / 2.0) - p_lo1 / 2.0) + (tl.floor(o_lo1 / 2.0) - o_lo1 / 2.0)
    x_lo1 = p_lo1 + o_lo1 - 2.0 * par_l
    par_0 = (tl.floor(p_hi0 / 2.0) - p_hi0 / 2.0) + (tl.floor(o_hi0 / 2.0) - o_hi0 / 2.0)
    x_hi0 = p_hi0 + o_hi0 - 2.0 * par_0

    xint = (65536.0 * x_hi1 + x_lo1) * 65536.0 + x_hi0
    sdiff = s_p - s_o
    res = xint + 0.5 * sdiff * (2.0 * xint + 1.0)
    res = tl.where(res > 0, 0.0, res)

    tl.store(out_ptr + i * W + kk, res)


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
        prod = torch.prod(x, dim=1, keepdim=True)
        out = torch.empty((x.shape[0], 1, H, W), device=x.device, dtype=torch.float32)
        T = 32
        K = W // T
        IG = x.shape[0] * H
        _xor_kernel[(IG * K,)](prod, self.other, out, W, K, T=T)
        return out
