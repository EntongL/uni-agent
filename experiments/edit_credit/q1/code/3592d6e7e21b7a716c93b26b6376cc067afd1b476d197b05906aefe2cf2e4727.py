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

    # fp32 -> (sign, int_part).  int_part is an exact fp32 integer when frac in {0, 0.5};
    # for the other fp32 magnitudes it is the 53-bit int the round-trip actually uses.
    prod_abs = tl.where(prod >= 0, prod, -prod)
    ip_p = tl.floor(prod_abs)
    s_p = tl.where(prod >= 0, 1.0, -1.0)

    other_abs = tl.where(other >= 0, other, -other)
    ip_o = tl.floor(other_abs)
    s_o = tl.where(other >= 0, 1.0, -1.0)

    # Split each non-negative int into a high 24-bit block (bits 24..47) and a low 24-bit
    # block (bits 0..23) -- exactly the bits fp32 carries (torch's int64 round-trip drops
    # bits 48..53, i.e. the sign/mantissa bits).  Each block < 2^24 is exact in fp32, and
    # the parity/XOR below stays exact in fp32.
    p_hi = tl.floor(ip_p / 16777216.0)
    p_lo = ip_p - 16777216.0 * p_hi
    o_hi = tl.floor(ip_o / 16777216.0)
    o_lo = ip_o - 16777216.0 * o_lo

    # --- XOR of the low 24-bit blocks (bits 0..23), split into two 12-bit halves ---
    p_lo_hi = tl.floor(p_lo / 4096.0)
    p_lo_lo = p_lo - 4096.0 * p_lo_hi
    o_lo_hi = tl.floor(o_lo / 4096.0)
    o_lo_lo = o_lo - 4096.0 * o_lo_hi
    phh = (tl.floor(p_lo_hi / 2.0) - p_lo_hi / 2.0) * (tl.floor(o_lo_hi / 2.0) - o_lo_hi / 2.0)
    phl = (tl.floor(p_lo_lo / 2.0) - p_lo_lo / 2.0) * (tl.floor(o_lo_lo / 2.0) - o_lo_lo / 2.0)
    x_lo_hi = p_lo_hi + o_lo_hi - 2.0 * phh
    x_lo_lo = p_lo_lo + o_lo_lo - 2.0 * phl
    x_lo = 4096.0 * x_lo_hi + x_lo_lo

    # --- XOR of the high 24-bit blocks (bits 24..47), split into two 12-bit halves ---
    p_hi_hi = tl.floor(p_hi / 4096.0)
    p_hi_lo = p_hi - 4096.0 * p_hi_hi
    o_hi_hi = tl.floor(o_hi / 4096.0)
    o_hi_lo = o_hi - 4096.0 * o_hi_hi
    pgh = (tl.floor(p_hi_hi / 2.0) - p_hi_hi / 2.0) * (tl.floor(o_hi_hi / 2.0) - o_hi_hi / 2.0)
    pgl = (tl.floor(p_hi_lo / 2.0) - p_hi_lo / 2.0) * (tl.floor(o_hi_lo / 2.0) - o_hi_lo / 2.0)
    x_hi_hi = p_hi_hi + o_hi_hi - 2.0 * pgh
    x_hi_lo = p_hi_lo + o_hi_lo - 2.0 * pgl
    x_hi = 4096.0 * x_hi_hi + x_hi_lo

    # 48-bit value = x_hi * 2^24 + x_lo (both terms < 2^24, exact in fp32)
    xint = 16777216.0 * x_hi + x_lo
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
