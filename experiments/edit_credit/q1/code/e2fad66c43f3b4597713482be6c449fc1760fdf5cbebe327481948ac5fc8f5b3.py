import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_round_kernel(
    Xp, Yp, n, p_pow_int, p_pow_frac, scale_pos, scale_neg,
    SCALE_POS_EXACT: tl.constexpr,
    P: tl.constexpr, D: tl.constexpr, NEG: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    m = o < n
    x = tl.load(Xp + o, mask=m, other=0.0)
    p = x.to(tl.float64)
    pw = tl.math.pow(p, tl.full((), P, dtype=tl.float64))
    pw = pw.to(x.dtype)
    if NEG:
        pw = -pw
    if SCALE_POS_EXACT:
        sc_pos = tl.full((), scale_pos, dtype=x.dtype)
        sc_neg = tl.full((), scale_neg, dtype=x.dtype)
        r = tl.where(pw >= 0.0,
                     tl.floor(pw * sc_pos + 0.5) * sc_neg,
                     tl.ceil(pw * sc_pos - 0.5) * sc_neg)
    else:
        sc_pos = tl.full((), scale_pos, dtype=tl.float64)
        sc_neg = tl.full((), scale_neg, dtype=tl.float64)
        r64 = tl.where(pw >= 0.0,
                       tl.floor(pw.to(tl.float64) * sc_pos + 0.5) * sc_neg,
                       tl.ceil(pw.to(tl.float64) * sc_pos - 0.5) * sc_neg)
        rp = r64.to(x.dtype)
        rn = (r64 - tl.full((), 1.0, dtype=tl.float64)).to(x.dtype)
        r = tl.where(rp > pw, rp, rn)
    tl.store(Yp + o, r, mask=m)


class ModelNew(nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super().__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals

    def forward(self, x):
        P = self.power_exponent
        D = self.round_decimals
        P_int = int(P)
        P_frac = P - P_int
        D_int = int(D)
        D_frac = D - D_int
        scale10 = 10 ** D_int
        s64 = float(scale10)
        neg = P_int % 2 == 1
        pf64 = float(tl.math.pow(2.0, P_int))
        ppow_int = float(int(round(pf64)))
        scale_pos_exact = (D_frac == 0.0) and (neg or P_frac == 0.0)
        sc_pos = ppow_int / s64 if scale_pos_exact else 1.0
        sc_neg = s64 / ppow_int if scale_pos_exact else 1.0
        out = torch.empty_like(x)
        n = x.numel()
        xflat = x.reshape(-1)
        oflat = out.reshape(-1)
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _pow_round_kernel[grid](
            xflat, oflat, n,
            P_int, P_frac, sc_pos, sc_neg,
            SCALE_POS_EXACT=scale_pos_exact,
            P=P, D=D, NEG=neg, BLOCK=BLOCK,
        )
        return out
