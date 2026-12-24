import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, S, BLOCK_SIZE: tl.constexpr):
    # Diagnostic: for the first row, compare three exp strategies for
    # log-softmax against the exact double lsm, and report (a) exp-vs-exp2
    # max relative error and (b) per-strategy max |lsm - exact_lsm|.
    LN2: tl.constexpr = 0.6931471805599453
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs).to(tl.float64)
    xbf = tl.load(X + offs)
    xbf64 = xbf.to(tl.float64)

    xmax = tl.max(xbf64, axis=0)
    d = xbf64 - xmax

    # strategy A: hardware exp2
    eA = tl.exp2(d * 1.4426950408889634).to(tl.float64)
    sA = tl.sum(eA, axis=0)
    lsmA = xbf64 - xmax - tl.log(sA)

    # strategy B: bf16-exact exp via floor/exp2
    k = tl.floor(d / LN2)
    r = d - k * LN2
    poly = ((((r * (1.0 / 120.0) + 1.0 / 24.0) * r + 1.0 / 6.0) * r + 0.5) * r + 1.0) * r + 1.0
    eB = (poly * tl.exp2(k)).to(tl.float64)
    sB = tl.sum(eB, axis=0)
    lsmB = xbf64 - xmax - tl.log(sB)

    # strategy C: bf16-exact exp via floor/2**k
    eC = (poly * (2.0 ** k)).to(tl.float64)
    sC = tl.sum(eC, axis=0)
    lsmC = xbf64 - xmax - tl.log(sC)

    # reference exact double lsm
    dmax = tl.max(d, axis=0)
    e = tl.exp(d - dmax)
    s = tl.sum(e, axis=0)
    lsm_ref = x - dmax - tl.log(s)

    # (a) exp vs exp2 relative error (elementwise, over valid d)
    eA_bf = tl.exp2(d * 1.4426950408889634).to(tl.float64)
    eA_hw = tl.exp(d).to(tl.float64)
    rel = tl.abs(eA_bf - eA_hw) / tl.maximum(eA_hw, 1e-30)
    m0 = tl.max(rel, axis=0)
    m1 = tl.min(rel, axis=0)

    # (b) per-strategy max |lsm - exact|
    dA = tl.max(tl.abs(lsmA - lsm_ref), axis=0)
    dB = tl.max(tl.abs(lsmB - lsm_ref), axis=0)
    dC = tl.max(tl.abs(lsmC - lsm_ref), axis=0)
    dref = tl.max(tl.abs(lsm_ref), axis=0)

    # also raw bf16 rounding of x
    xr = tl.max(tl.abs(x - xbf64), axis=0)

    tl.store(S + 0, m0)
    tl.store(S + 1, m1)
    tl.store(S + 2, dA)
    tl.store(S + 3, dB)
    tl.store(S + 4, dC)
    tl.store(S + 5, dref)
    tl.store(S + 6, xr)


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
        names = ['exp_vs_exp2_maxrel', 'exp_vs_exp2_minrel',
                 'dA_hwexp2', 'dB_floor_exp2', 'dC_floor_2pow',
                 'maxabs_lsmref', 'maxbf16_round_x']
        print("DIAG:", {n: float(v) for n, v in zip(names, vals[:7])})
        return x
