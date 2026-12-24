import torch
import torch.nn as nn
import triton
import triton.language as tl

# tan(x) hand-rolled in IEEE float32 using ONLY vbrc-supported ops
# (arith/cmp/select/fdivf/fma/sinf/cosf). No float '//', no int '%', no fmod,
# no float64, and no external libdevice call (the old hand _tan + fmod region
# produced an op that BiSheng's HIR verifier rejected at the call site).
#
#   k = trunc(x*(2/pi) + 0.5)         (round-half-away-from-zero; no float '//')
#   r = x - k*pi                      (Cody-Waite; pi = HPI + D)
#   tan(x) = s/c when k even, else -c/s
# where s = r + r*P(r^2), P a Chebyshev polynomial valid for |r| <= pi/2.

_HPI_F: tl.constexpr = 1.57079632679489661923132169163975144209858469968755
_HPI_F2: tl.constexpr = 1.57079632679489661923132169163975144209858469968755
_PI_D_F: tl.constexpr = -1.9106330468387914339747427880743843550653423960455326e-9
_INV2PI_F: tl.constexpr = 0.63661977236758134307553505349005744819656834488667


@triton.jit
def _tan(x):
    x = x.to(tl.float32)
    q = x * _INV2PI_F + 0.5
    kf = tl.where(q < 0.0, -tl.trunc(-q), tl.trunc(q))   # round half away from 0, no float //
    r = x - kf * _HPI_F
    r = r - kf * _PI_D_F
    t = r * r
    # P(t) = c0 + c1*t + ... + c14*t^14  (Horner)
    p = t * 6.1787686653796335914e-21
    p = p * t - 3.0990836797887367443e-19
    p = p * t + 2.3572945049468830955e-17
    p = p * t - 3.5279204951763339531e-16
    p = p * t + 8.6327578969022757075e-15
    p = p * t - 4.0395254655996979399e-13
    p = p * t + 4.0655886921809785934e-11
    p = p * t - 7.8278677524794494156e-10
    p = p * t + 3.5579824638041514228e-08
    p = p * t - 3.8724409093670937836e-06
    p = p * t + 1.4487841356243294334e-04
    p = p * t - 2.3294656855657974353e-03
    p = p * t + 1.9379974310836415476e-02
    p = p * t - 5.9127433665926340286e-02
    s = r + r * p                       # sin(r) for |r| <= pi/2
    c = tl.cos(r)
    # 1/u via fdivf (ieee division); branch selects even/odd quadrant
    even = tl.where((kf < 0.0) ^ (r < 0.0), 0.0, 1.0)   # even <=> (kf<0)==(r<0)
    y = tl.where(even == 1.0, (1.0 / c) * s, -(1.0 / s) * c)
    return y.to(x.dtype)


@triton.jit
def _ri_tan_kernel(X, OUT, n_out, C, r, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_out
    # explicit integer ops (floordiv -> sdiv/udiv, mod -> srem/urem), all int32
    row = offs // C
    col = offs % C
    src = row // r
    x = tl.load(X + src * C + col, mask=mask)
    y = _tan(x)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        x = x.contiguous()
        r = int(self.repeat_interleave_values)
        dim = int(self.repeat_interleave_dim)
        shape = list(x.shape)
        if dim == 0:
            C = 1
            for s in shape[1:]:
                C *= s
            out_shape = [shape[0] * r] + shape[1:]
        else:
            C = shape[-1]
            out_shape = shape[:-1] + [C * r]
        out = torch.empty(tuple(out_shape), dtype=x.dtype, device=x.device)
        n_out = out.numel()
        if n_out == 0:
            return out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_out, BLOCK_SIZE),)
        _ri_tan_kernel[grid](x, out, n_out, C, r, BLOCK_SIZE=BLOCK_SIZE)
        return out
