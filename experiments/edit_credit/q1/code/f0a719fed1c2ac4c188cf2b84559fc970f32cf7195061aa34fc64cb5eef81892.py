import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, S, BLOCK_SIZE: tl.constexpr):
    # All math mirrors the bf16 pipeline of torch.nn.LogSoftmax(dim=1) + F.gelu
    # (bf16 exp/sum/log/gelu). We only vary the *Triton exp formulation* for the
    # softmax exponentials and measure max |diff| vs that bf16 reference.
    offs = tl.arange(0, BLOCK_SIZE)
    xb = tl.load(X + offs)          # bf16
    x = xb.to(tl.float32)

    xmax = tl.max(xb, axis=0)       # bf16 scalar (torch bf16 max)
    xmax32 = xmax.to(tl.float32)
    d = x - xmax32                  # fp32

    def gelu_bf16(t):
        # t bf16 -> bf16 gelu, mirroring torch bf16 F.gelu
        c = t * 0.7978845608028654.to(tl.float32)  # 0.5*sqrt(2/pi)
        z = c + 0.044715 * c * c * c
        y = (1.0 + tl.erf(z)).to(tl.float32)
        return (0.5 * t * y).to(tl.float32)

    # reference lsm in fp32-from-bf16
    e_ref = tl.exp(d)                       # fp32 (torch bf16 exp -> nearest bf16)
    s_ref = tl.sum(e_ref, axis=0)
    lsm = x - xmax32 - tl.log(s_ref)
    lsm_bf = lsm.to(tl.bfloat16)
    ref = gelu_bf16(lsm_bf)

    # V0: fp32 tl.exp, gelu fp32 (no bf16 intermediate)
    lsm0 = (x - xmax32 - tl.log(s_ref)).to(tl.float32)
    v0 = gelu_bf16(lsm0.to(tl.bfloat16))

    # V1: hardware exp2
    e1 = tl.exp2(d * 1.4426950408889634)
    s1 = tl.sum(e1, axis=0)
    lsm1 = x - xmax32 - tl.log(s1)
    v1 = gelu_bf16(lsm1.to(tl.bfloat16))

    # V2: bf16-exact Taylor exp (16 terms, forward Horner)
    r = d
    p = 1.0
    for i in range(1, 16):
        p = p * r + 1.0 / float(__import__('math').factorial(i))
    e2 = p
    s2 = tl.sum(e2, axis=0)
    lsm2 = x - xmax32 - tl.log(s2)
    v2 = gelu_bf16(lsm2.to(tl.bfloat16))

    # V3: fp32 Taylor exp (16 terms)
    r3 = d
    p3 = 1.0
    for i in range(1, 16):
        p3 = p3 * r3 + 1.0 / float(__import__('math').factorial(i))
    e3 = p3
    s3 = tl.sum(e3, axis=0)
    lsm3 = x - xmax32 - tl.log(s3)
    v3 = gelu_bf16(lsm3.to(tl.bfloat16))

    m0 = tl.max(tl.abs(v0 - ref), axis=0)
    m1 = tl.max(tl.abs(v1 - ref), axis=0)
    m2 = tl.max(tl.abs(v2 - ref), axis=0)
    m3 = tl.max(tl.abs(v3 - ref), axis=0)
    rmax = tl.max(tl.abs(ref), axis=0)
    lsmmax = tl.max(tl.abs(lsm_bf), axis=0)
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
        names = ['V0_fpe32', 'V1_exp2', 'V2_taylor_bf16', 'V3_taylor_fp32',
                 'ref_max', 'lsm_absmax', 'lsm_min', 'd_max']
        print("DIAG:", {n: float(v) for n, v in zip(names, vals)})
        # also print a couple of torch bf16 stats for scale
        with torch.no_grad():
            rb = x.to(torch.bfloat16)
            lsb = nn.LogSoftmax(dim=1)(rb)
            gb = F.gelu(lsb)
        print("TORCH:", "out_max=%.5g out_min=%.5g lsm_min=%.5g lsm_max=%.5g" % (
            float(gb.max()), float(gb.min()), float(lsb.min()), float(lsb.max())))
        return x
