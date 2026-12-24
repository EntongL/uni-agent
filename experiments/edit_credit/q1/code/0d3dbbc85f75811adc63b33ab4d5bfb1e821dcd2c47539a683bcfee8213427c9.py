import math

import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_min_kernel(X, Y, x_at_t, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    x_at = tl.load(x_at_t)

    half_pi = 1.57079632679489661923
    pi = 3.14159265358979323846

    # ---- acos(x) = atan2(y,x), y=sqrt(1-x^2), x in [-1,1] ----
    # No tl.acos/atan2/atan available; arctan(z) via the exp/log identity
    #   arctan(z)=2*atan(sqrt((1-z)/(1+z)))/(1+z),  atan(u)=atanh(2u/(1+u^2))=(log(1+v)-log(1-v))/2
    # y>=0 and x in [-1,1] => z=y/x>=0, so acos is strictly decreasing in x over [-1,1].

    x_pos = tl.maximum(x, 0.0)
    y = tl.sqrt(tl.maximum(1.0 - x * x, 0.0))
    zp = y / tl.maximum(x_pos, 1.0e-12)
    w1 = 1.0 + zp
    v = (2.0 * zp) / (1.0 + zp * zp)
    atan_p = 0.5 * (tl.log(1.0 + v) - tl.log(1.0 - v))
    atan_p = tl.where(zp < 1.0, (2.0 * atan_p) / w1, half_pi)
    val_p = tl.where(zp == 0.0, 0.0, atan_p)

    x_neg = tl.minimum(x, 0.0)
    zn = y / tl.maximum(tl.abs(x_neg), 1.0e-12)
    z1 = 1.0 + zn
    vn = (2.0 * zn) / (1.0 + zn * zn)
    atan_n = 0.5 * (tl.log(1.0 + vn) - tl.log(1.0 - vn))
    atan_n = tl.where(zn < 1.0, (2.0 * atan_n) / z1, half_pi)
    val_n = tl.where(zn == 0.0, pi, pi - atan_n)

    val = tl.where(x >= 0.0, val_p, val_n)
    val = tl.where((x == 0.0) & (y >= 0.0), half_pi, val)
    val = tl.where(x == 1.0, 0.0, val)
    val = tl.where(x == -1.0, pi, val)

    # ---- clamp_min(acos, m) == acos(min(x, x_at)); x_at = acos^-1(m) in [-1,1] ----
    # For m==pi (x_at==1) and m==-pi (x_at==-1) out_x collapses to x and out_mid==acos.
    out_x = tl.where(x > x_at, x_at, x)
    xt = tl.maximum(out_x, 0.0)
    yt = tl.sqrt(tl.maximum(1.0 - out_x * out_x, 0.0))
    zt = yt / tl.maximum(xt, 1.0e-12)
    wt = 1.0 + zt
    vt = (2.0 * zt) / (1.0 + zt * zt)
    at = 0.5 * (tl.log(1.0 + vt) - tl.log(1.0 - vt))
    at = tl.where(zt < 1.0, (2.0 * at) / wt, half_pi)
    out_mid = tl.where(zt == 0.0, 0.0, at)

    tl.store(Y + offs, out_mid, mask=mask)


def _bisect_x_at(min_value, iters=120):
    # x_at = acos^-1(min_value) in [-1,1]; acos strictly decreasing => x_at = hi after bisection.
    if min_value >= math.pi:
        return 1.0
    if min_value <= -math.pi:
        return -1.0
    lo, hi = -1.0, 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        val = math.acos(mid)
        if val >= min_value:
            lo = mid
        else:
            hi = mid
    return hi


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = float(min_value)
        self.x_at = _bisect_x_at(self.min_value)

    def forward(self, x):
        x32 = x.to(torch.float32)
        N = x32.numel()
        out = torch.empty_like(x32)
        if N > 0:
            x_flat = x32.reshape(-1)
            out_flat = out.reshape(-1)
            x_at_c = torch.tensor(self.x_at, dtype=torch.float32)
            BLOCK_SIZE = 128
            grid = (triton.cdiv(N, BLOCK_SIZE),)
            _acos_clamp_min_kernel[grid](x_flat, out_flat, x_at_c, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
