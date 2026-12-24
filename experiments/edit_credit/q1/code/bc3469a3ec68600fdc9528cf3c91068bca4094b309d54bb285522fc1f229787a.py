import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, S, BLOCK_SIZE: tl.constexpr):
    # For the first row, compare two floor-free exp strategies for
    # log-softmax against the exact double lsm:
    #   A: hardware tl.exp2((x-xmax)*ln2e)
    #   B: bf16-exact Taylor exp (residual ~1e-4, no floor/exp2/log)
    # Reports max|lsmA-ref|, max|lsmB-ref|, exp-vs-exp2 max rel err, and the
    # max |x-xmax| (the range of the Taylor argument).
    LN2: tl.constexpr = 0.6931471805599453
    offs = tl.arange(0, BLOCK_SIZE)
    xbf = tl.load(X + offs)
    xbf64 = xbf.to(tl.float64)
    x = xbf64

    xmax = tl.max(xbf64, axis=0)
    d = xbf64 - xmax

    # A: hardware exp2
    eA = tl.exp2(d * 1.4426950408889634).to(tl.float64)
    sA = tl.sum(eA, axis=0)
    lsmA = xbf64 - xmax - tl.log(sA)

    # B: bf16-exact Taylor exp (no floor/exp2/log)
    r = d
    poly = (((((((((((r * (1.0 / 3628800.0) + 1.0 / 362880.0) * r + 1.0 / 40320.0) * r
                 + 1.0 / 5040.0) * r + 1.0 / 720.0) * r + 1.0 / 120.0) * r
               + 1.0 / 24.0) * r + 1.0 / 6.0) * r + 0.5) * r + 1.0) * r + 1.0) * r + 1.0
    eB = poly.to(tl.float64)
    sB = tl.sum(eB, axis=0)
    lsmB = xbf64 - xmax - tl.log(sB)

    # reference exact double lsm
    e = tl.exp(d)
    s = tl.sum(e, axis=0)
    lsm_ref = x - xmax - tl.log(s)

    dA = tl.max(tl.abs(lsmA - lsm_ref), axis=0)
    dB = tl.max(tl.abs(lsmB - lsm_ref), axis=0)

    # exp vs exp2 relative error
    e_hw = tl.exp(d).to(tl.float64)
    rel = tl.abs(eA - e_hw) / tl.maximum(e_hw, 1e-30)
    mrel = tl.max(rel, axis=0)

    maxd = tl.max(tl.abs(d), axis=0)
    dref = tl.max(tl.abs(lsm_ref), axis=0)
    xr = tl.max(tl.abs(x - xbf64), axis=0)

    tl.store(S + 0, dA)
    tl.store(S + 1, dB)
    tl.store(S + 2, mrel)
    tl.store(S + 3, maxd)
    tl.store(S + 4, dref)
    tl.store(S + 5, xr)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_cols = x.shape[1]
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        S = torch.zeros(8, dtype=torch.float64, device=x.device)
        _diag_kernel[(1,)](x, S, BLOCK_SIZE=BLOCK_SIZE)
        vals = S.cpu().tolist()
        names = ['dA_hwexp2', 'dB_taylor', 'exp_vs_exp2_maxrel',
                 'maxabs_d', 'maxabs_lsmref', 'maxbf16_round_x']
        print("DIAG:", {n: float(v) for n, v in zip(names, vals[:6])})
        return x
