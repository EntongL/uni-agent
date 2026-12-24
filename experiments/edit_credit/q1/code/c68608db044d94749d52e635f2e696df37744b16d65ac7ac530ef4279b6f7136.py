import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as _ld


# Byte-level probe for the ACTUAL backend (decides, empirically, which single
# f32 RNE primitive is available and what it yields on half cases).  Ops used
# are f32-only (abs/add/sub/mul/cmp) plus single-f32 RNE rounds; NO f64/i64,
# NO bitcast, NO f16.  Each channel is written to a distinct offset of the
# returned buffer; a probe script reads the exact f32 bytes.
@triton.jit
def _probe_kernel(X, Y, n, BS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    m = offs < n
    x = tl.load(X + offs, mask=m)
    ax = tl.abs(x)
    sgn = ax - x                       # 0.0 if x>=0 else -2x
    xi = x.to(tl.int32)                # f32->i32 truncation toward zero
    r0 = _ld.round(x)                  # single RNE of x  (candidate A)
    rax = _ld.round(ax)                # RNE of |x|
    rnegx = _ld.round(-x)              # RNE of -x
    rnegax = _ld.round(-ax)            # RNE of -|x|
    rm = _ld.round(x - 0.5)            # RNE(x-0.5)  <- distinguishes RNE vs AWA
    # magnitude+sign RNE reconstruction (no truncation, no f64):
    #   rmag = |rm| in {0,1}; r_mag = RNE(|x| - 0.5 + 0.5*rmag) in {0,1}
    #   r = r_mag + sgn*(rm - rmag)  => +r_mag (x>=0) or -r_mag (x<0).
    rmag = tl.abs(rm)
    r_mag = _ld.round(ax - 0.5 + 0.5 * rmag)
    r = r_mag + sgn * (rm - rmag)
    tl.store(Y + offs + 0 * n, x, mask=m)          # raw x
    tl.store(Y + offs + 1 * n, xi, mask=m)         # trunc(x)
    tl.store(Y + offs + 2 * n, r0, mask=m)         # RNE(x)
    tl.store(Y + offs + 3 * n, rax, mask=m)        # RNE(|x|)
    tl.store(Y + offs + 4 * n, rnegx, mask=m)      # RNE(-x)
    tl.store(Y + offs + 5 * n, rnegax, mask=m)     # RNE(-|x|)
    tl.store(Y + offs + 6 * n, r, mask=m)          # RNE(x) magnitude+sign
    tl.store(Y + offs + 7 * n, sgn, mask=m)        # sign probe
    tl.store(Y + offs + 8 * n, rm, mask=m)         # RNE(x-0.5)
    tl.store(Y + offs + 9 * n, r_mag, mask=m)      # |x|->{0,1}


def _probe(x):
    n = x.numel()
    C = 10
    y = torch.empty((C * n,), device=x.device, dtype=torch.float32)
    BS = 256
    grid = (triton.cdiv(n, BS),)
    _probe_kernel[grid](x, y, n, BS=BS)
    return y


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        return _probe(x)
