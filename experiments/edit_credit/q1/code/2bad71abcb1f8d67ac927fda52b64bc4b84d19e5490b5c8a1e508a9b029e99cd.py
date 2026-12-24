import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

# reciprocal factorials for a 16-term exp Taylor series (constexpr so usable in-kernel)
_RIFACT = tl.constexpr(tuple(1.0 / math.factorial(i) for i in range(16)))


@triton.jit
def _diag_kernel(X, S, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    xb = tl.load(X + offs)          # bf16
    x = xb.to(tl.float32)

    xmax = tl.max(xb, axis=0)       # bf16 scalar (torch bf16 max)
    xmax32 = xmax.to(tl.float32)
    d = x - xmax32                  # fp32

    C = 0.7978845608028654          # 0.5*sqrt(2/pi)
    K = 0.044715

    # ---- reference: fp32-from-bf16 lsm, bf16 gelu (mirrors torch bf16) ----
    e_ref = tl.exp(d)
    s_ref = tl.sum(e_ref, axis=0)
    lsm = x - xmax32 - tl.log(s_ref)
    lsm_bf = lsm.to(tl.bfloat16)
    rr = lsm_bf.to(tl.float32)
    cr = rr * C
    zr = cr + K * cr * cr * cr
    ref = 0.5 * rr * (1.0 + tl.erf(zr))

    # ---- V0: fp32 tl.exp, fp32 gelu ----
    lsm0 = x - xmax32 - tl.log(s_ref)
    r0 = lsm0
    c0 = r0 * C
    z0 = c0 + K * c0 * c0 * c0
    v0 = 0.5 * r0 * (1.0 + tl.erf(z0))
    m0 = tl.max(tl.abs(v0 - ref), axis=0)

    # ---- V1: hardware exp2, fp32 gelu ----
    e1 = tl.exp2(d * 1.4426950408889634)
    s1 = tl.sum(e1, axis=0)
    lsm1 = x - xmax32 - tl.log(s1)
    r1 = lsm1
    c1 = r1 * C
    z1 = c1 + K * c1 * c1 * c1
    v1 = 0.5 * r1 * (1.0 + tl.erf(z1))
    m1 = tl.max(tl.abs(v1 - ref), axis=0)

    # ---- V2: Taylor exp (16 terms), fp32 gelu ----
    p2 = 1.0
    r2 = d
    for i in range(1, 16):
        r2 = r2 * d
        p2 = p2 + r2 * _RIFACT[i]
    e2 = p2
    s2 = tl.sum(e2, axis=0)
    lsm2 = x - xmax32 - tl.log(s2)
    r2g = lsm2
    c2 = r2g * C
    z2 = c2 + K * c2 * c2 * c2
    v2 = 0.5 * r2g * (1.0 + tl.erf(z2))
    m2 = tl.max(tl.abs(v2 - ref), axis=0)

    # ---- V3: fp32 Taylor exp (16 terms), fp32 gelu (same math as V2, kept for parity) ----
    p3 = 1.0
    r3 = d
    for i in range(1, 16):
        r3 = r3 * d
        p3 = p3 + r3 * _RIFACT[i]
    e3 = p3
    s3 = tl.sum(e3, axis=0)
    lsm3 = x - xmax32 - tl.log(s3)
    r3g = lsm3
    c3 = r3g * C
    z3 = c3 + K * c3 * c3 * c3
    v3 = 0.5 * r3g * (1.0 + tl.erf(z3))
    m3 = tl.max(tl.abs(v3 - ref), axis=0)

    rmax = tl.max(tl.abs(ref), axis=0)
    lsmmax = tl.max(tl.abs(lsm_bf.to(tl.float32)), axis=0)
    lsmmin = tl.min(lsm_bf.to(tl.float32), axis=0)
    dmax = tl.max(tl.abs(d), axis=0)

    tl.store(S + 0, m0)
    tl.store(S + 1, m1)
    tl.store(S + 2, m2)
    tl.store(S + 3, m3)
    tl.store(S + 4, rmax)
    tl.store(S + 5, lsmmax)
    tl.store(S + 6, lsmmin)
    tl.store(S + 7, dmax)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        BLOCK_SIZE = triton.next_power_of_2(x.shape[1])
        S = torch.zeros(8, dtype=torch.float64, device=x.device)
        _diag_kernel[(1,)](x, S, BLOCK_SIZE=BLOCK_SIZE)
        vals = S.cpu().tolist()
        names = ['V0_fpe32', 'V1_exp2', 'V2_taylor', 'V3_taylor',
                 'ref_max', 'lsm_absmax', 'lsm_min', 'd_max']
        print("DIAG:", {n: float(v) for n, v in zip(names, vals)})
        with torch.no_grad():
            rb = x.to(torch.bfloat16)
            lsb = nn.LogSoftmax(dim=1)(rb)
            gb = F.gelu(lsb)
        print("TORCH:", "out_max=%.5g out_min=%.5g lsm_min=%.5g lsm_max=%.5g" % (
            float(gb.max()), float(gb.min()), float(lsb.min()), float(lsb.max())))
        return x
