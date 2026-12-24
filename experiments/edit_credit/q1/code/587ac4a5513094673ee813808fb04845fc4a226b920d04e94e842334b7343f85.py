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
    pw = tl.math.pow(x, P)
    if NEG:
        pw = -pw
    if SCALE_POS_EXACT:
        sc_pos = tl.full((), scale_pos, dtype=x.dtype)
        sc_neg = tl.full((), scale_neg, dtype=x.dtype)
        t = pw * sc_pos
        r = tl.where(pw >= 0.0,
                     tl.floor(t + 0.5) * sc_neg,
                     tl.ceil(t - 0.5) * sc_neg)
    else:
        x64 = x.to(tl.float64)
        pw64 = tl.math.pow(x64, P)
        if NEG:
            pw64 = -pw64
        sc_pos64 = tl.full((), scale_pos, dtype=tl.float64)
        sc_neg64 = tl.full((), scale_neg, dtype=tl.float64)
        r64 = tl.where(pw64 >= 0.0,
                       tl.floor(pw64 * sc_pos64 + 0.5) * sc_neg64,
                       tl.ceil(pw64 * sc_pos64 - 0.5) * sc_neg64)
        rp = r64.to(x.dtype)
        rn = (r64 - tl.full((), 1.0, dtype=tl.float64)).to(x.dtype)
        r = tl.where(rp > pw64.to(x.dtype), rp, rn)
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
        ppow_int = float(2 ** P_int)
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
