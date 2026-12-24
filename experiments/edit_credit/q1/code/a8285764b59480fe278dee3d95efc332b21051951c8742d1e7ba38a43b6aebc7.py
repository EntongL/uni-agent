import struct

import torch
import torch.nn as nn
import triton
import triton.language as tl


def _f32_next_down(v):
    b = struct.unpack("<I", struct.pack("<f", v))[0]
    return struct.unpack("<f", struct.pack("<I", b - 1))[0]


def _f32_next_up(v):
    b = struct.unpack("<I", struct.pack("<f", v))[0]
    return struct.unpack("<f", struct.pack("<I", b + 1))[0]


@triton.jit
def _round_up_f32(zf):
    return (zf + tl.where(zf > 0.0, tl.full((), 1.0, dtype=tl.float32), tl.full((), -1.0, dtype=tl.float32)) * tl.full((), 5.9604645e-08, dtype=tl.float32)).to(tl.float32)


@triton.jit
def _mul_up_f32(a, b):
    return _round_up_f32((a.to(tl.float32) * b).to(tl.float32))


@triton.jit
def _pow_round_kernel(
    Xp, Yp, n, pow2_up, sc_pos, sc_neg,
    SCALE_POS_EXACT: tl.constexpr,
    P: tl.constexpr, D: tl.constexpr, NEG: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    m = o < n
    x = tl.load(Xp + o, mask=m, other=0.0)
    xf = x.to(tl.float32)
    x64 = xf.to(tl.float64)
    pw64 = tl.math.pow(x64, P)
    pw64 = pw64.to(tl.float32).to(tl.float64)
    pw2_up = tl.full((), pow2_up, dtype=tl.float64)
    pw64 = tl.where(pw64 < pw2_up, pw2_up, pw64)
    if NEG:
        pw64 = -pw64
    pw32 = pw64.to(tl.float32)
    if SCALE_POS_EXACT:
        scp = tl.full((), sc_pos, dtype=tl.float32)
        scn = tl.full((), sc_neg, dtype=tl.float32)
        prod = _mul_up_f32(pw32, scp)
        r = tl.where(pw32 >= 0.0, tl.floor(prod + 0.5) * scn, tl.ceil(prod - 0.5) * scn)
    else:
        scp64 = tl.full((), sc_pos, dtype=tl.float64)
        scn64 = tl.full((), sc_neg, dtype=tl.float64)
        r64 = tl.where(pw64 >= 0.0, tl.floor(pw64 * scp64 + 0.5) * scn64, tl.ceil(pw64 * scp64 - 0.5) * scn64)
        rp = r64.to(xf.dtype)
        rn = (r64 - tl.full((), 1.0, dtype=tl.float64)).to(xf.dtype)
        r = tl.where(rp > pw32, rp, rn)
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
        s10 = 10 ** D_int
        s64 = float(s10)
        neg = (P_int % 2 == 1)
        scale_pos_exact = (D_frac == 0.0) and (neg or P_frac == 0.0)
        pow2_up = float(_f32_next_up(2.0 ** P_int))
        if scale_pos_exact:
            sc_pos = pow2_up / s64
            sc_neg = s64 / pow2_up
        else:
            sc_pos = 1.0
            sc_neg = 1.0
        out = torch.empty_like(x)
        n = x.numel()
        xflat = x.reshape(-1)
        oflat = out.reshape(-1)
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _pow_round_kernel[grid](
            xflat, oflat, n, pow2_up, sc_pos, sc_neg,
            SCALE_POS_EXACT=scale_pos_exact,
            P=P, D=D, NEG=neg, BLOCK=BLOCK,
        )
        return out
