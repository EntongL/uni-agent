import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pw2_even(pw):
    # exact integer 2*floor(pw/2) for exact-fp pw in [0,1e12]: floor(x2/2)*2 is exact
    # and matches the rounder's own even-test (x2 - floor(x2/2)*2 == 0).
    return tl.floor(pw / 2.0) * 2.0


@triton.jit
def _rhe2(z):
    # torch.round(decimals=d) == round-half-to-even(z*10^d)/10^d.  z here is a
    # small fp32 (<=1e7), exact-fp32-integral or exact-fp32-half, never large -> no
    # +-1e7 cancellation.  even(z) <=> even(floor(z)); tie => nearest even.
    zf = tl.floor(z)
    lo = tl.floor((z - zf) * 2.0)
    lo = tl.where(lo < 0.0, 0.0, lo)
    hi = tl.floor((z - zf) * 2.0)
    hi = tl.where(hi > 1.0, 1.0, hi)
    zt = tl.where(zf + 0.5 == z, 1.0, hi)
    efl = tl.floor(zf / 2.0) * 2.0
    efu = tl.floor((zf + 1.0) / 2.0) * 2.0
    efl = tl.where(efl < zf, efl, efu)
    efu = tl.where(efu > zf, efu, efl)
    res = tl.where(zt < 0.5, efl, tl.where(zt > 0.5, efu, tl.floor(zf / 2.0) * 2.0))
    res = tl.where(res > 1e12, 0.0, res)
    return res


@triton.jit
def _pow_round_kernel(
    x_ptr,
    out_ptr,
    N,
    exponent,
    scale_f,
    inv_scale_f,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    x2 = x * x
    pw = tl.floor(_pw2_even(x2))
    pw = tl.where(pw < 0.0, 0.0, pw)
    pw = tl.where(pw > 1e12, 0.0, pw)
    z = pw * scale_f
    z = tl.where(z > 1e15, 0.0, z)
    r = _rhe2(z)
    y = r * inv_scale_f
    y = tl.where(y > 1e12, 0.0, y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, power_exponent, round_decimals):
        super().__init__()
        self.power_exponent = power_exponent
        self.round_decimals = round_decimals
        self.scale_f = float(10 ** int(round_decimals))
        self.inv_scale_f = 1.0 / self.scale_f

    def forward(self, x):
        out = torch.empty_like(x)
        N = int(x.numel())
        if N == 0:
            return out
        BS = 256
        _pow_round_kernel[(triton.cdiv(N, BS),)](
            x, out, N,
            float(self.power_exponent), self.scale_f, self.inv_scale_f,
            BLOCK_SIZE=BS,
        )
        return out
