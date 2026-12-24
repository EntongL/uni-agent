import torch
import torch.nn as nn
import triton
import triton.language as tl

# tan(x) hand-rolled in IEEE float32 using ONLY vbrc-supported ops
# (arith/cmp/select/fdivf/sinf/cosf/floorf). No float '//', no int '%', no fmod,
# no float64, no external libdevice call (the original hand _tan + fmod region
# produced an op BiSheng's HIR verifier rejected at the call site).
#
#   kf = floor(x*inv2pi) + (frac(x*inv2pi) >= 0.5)     # round-half-away, exact
#   r  = x - kf*pi                                      # Cody-Waite, pi = HPI + D
#   tan(x) = sin(r)/cos(r) when kf even, else -cos(r)/sin(r)
# sin/cos are exact for |r| <= pi/2; the quadrant branch restores the sign.

_HPI_F: tl.constexpr = 1.57079632679489661923132169163975144209858469968755
_PI_D_F: tl.constexpr = -1.9106330468387914339747427880743843550653423960455326e-9
_INV2PI_F: tl.constexpr = 0.63661977236758134307553505349005744819656834488667


@triton.jit
def _tan(x):
    x = x.to(tl.float32)
    q = x * _INV2PI_F
    kf0 = tl.floor(q)
    f = q - kf0                       # frac(x*inv2pi) in [0, 1)
    kf = kf0 + tl.where(f >= 0.5, 1.0, 0.0)   # round half away from zero
    r = x - kf * _HPI_F
    r = r - kf * _PI_D_F
    s = tl.sin(r)
    c = tl.cos(r)
    # kf even iff (kf<0)==(r<0)  <=>  sign(kf)==sign(r)
    even = tl.where((kf < 0.0) ^ (r < 0.0), 0.0, 1.0)
    y = tl.where(even == 1.0, s / c, -c / s)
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
