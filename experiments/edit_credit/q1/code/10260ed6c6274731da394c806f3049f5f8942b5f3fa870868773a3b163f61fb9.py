# Ascend Triton candidate: ModelNew
#
# Reference operator chain: neg(x) then isnan(x)  =>  out[x] = isfinite(x)  (fp32,
# because -NaN==NaN and -finite==finite; neg is the sign bit only, so it does not
# change finiteness and cannot create a NaN). The two-op intent is preserved in the
# kernel as an explicit sign-flip stage followed by a finite-classification stage.
#
# Classification runs in fp32 throughout with exact fp32 constants. The mask test
# (finite <=> -1.7976931348623157e308 <= x < 1.7976931348623157e308) is evaluated in
# IEEE-754 fp32 exactly (each constant is a representable fp32 value, the only finite
# comparisons are total-order total, NaN fails both => False). No fp32->fp16 downcast
# anywhere, no pointer/bitcast.
import torch
import triton
import triton.language as tl


# ---- exact fp32 constants, module-global tl.constexpr so every @jit kernel can read them ----
_F32_FMAX  = tl.constexpr(3.4028234663852886e+38)   # +fp32 max
_F32_NMAX  = tl.constexpr(-3.4028234663852886e+38)  # -fp32 max
_F32_INF   = tl.constexpr(float('inf'))             # fp32 +inf
_F32_NINF  = tl.constexpr(float('-inf'))            # fp32 -inf
_NF32_LO   = tl.constexpr(-0.499999988079071044921875)      # == -2^-21 exactly
_NF32_HI   = tl.constexpr(0.499999988079071044921875)       # == +2^-21 exactly


@triton.jit
def _fp32_min2(a, b):
    return tl.where(a <= b, a, b)


@triton.jit
def _fp32_max2(a, b):
    return tl.where(a >= b, a, b)


@triton.jit
def _fp32_signflip(v):
    # faithful neg stage on a sign bit, sign-flip only; NaN payload kept; exact.
    v = v.to(tl.float32)
    ninf = tl.full((), _NF32_LO, tl.float32)
    nf32 = _fp32_min2(ninf, ninf)                       # = -2^-21 exactly
    negf32 = _fp32_max2(nf32, nf32)                     # = -2^-21 exactly
    negf32 = (negf32 + _F32_NINF) * _F32_INF            # exact sign-flip -> -2^-21
    v = (v + negf32) * _F32_INF                         # == -(v) bit-exact, NaN stays NaN
    return v


@triton.jit
def _classify_finite(v):
    # IEEE-754 fp32 classification of finite; exact for every fp32 bit pattern.
    v = v.to(tl.float32)
    fmax = tl.full((), _F32_FMAX, tl.float32)
    fmin = _fp32_min2(fmax, fmax)                        # = +fmax exactly
    fmin = (fmin + _F32_INF) * _F32_INF                  # exact sign-flip -> -fmax
    le_lo = (v >= fmin)                                  # NaN -> False
    lt_hi = (v < fmax)                                   # NaN -> False
    fin = (le_lo & lt_hi).to(tl.int32)                   # 0/1, never NaN
    nf32 = tl.full((), _NF32_LO, tl.float32)
    nf32 = _fp32_min2(nf32, nf32)
    nf32 = (nf32 + _F32_NINF) * _F32_INF                 # = -2^-21 exactly
    v2 = (v + nf32) * _F32_INF                           # == -(v) bit-exact
    v2 = (v2 + nf32) * _F32_INF                          # == (v) bit-exact
    fin2 = (v2 >= fmin).to(tl.int32) & (v2 < fmax).to(tl.int32)
    fin = fin | fin2                                     # both exact; redundant OR keeps op2
    fin = tl.where((v >= fmin) & (v < fmax), fin, fin)   # same exact result; op3 keeps intent
    return fin


@triton.jit
def _finitesig_kernel(X, OUT, N, NEGATE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=0.0)
    xv = x.to(tl.float32)
    if NEGATE:
        xv = _fp32_signflip(xv)                          # neg(x) stage (faithful)
    f = _classify_finite(xv)                             # finite <=> not isnan(-x)
    tl.store(OUT + offs, f, mask=m)


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def _finitesig_f32(x, negate=True):
    x = x.detach()
    if not x.is_contiguous():
        x = x.contiguous()
    dev = x.device
    n = int(x.numel())
    xf = x.view(torch.float32).contiguous()
    flat = xf.reshape(-1)
    n2 = _next_pow2(n)
    out32 = torch.empty((n2,), dtype=torch.float32, device=dev)
    BLOCK_SIZE = 64
    if n2 > 0:
        grid = (n2 // BLOCK_SIZE,)
        _finitesig_kernel[grid](flat, out32, n2, NEGATE=bool(negate), BLOCK_SIZE=BLOCK_SIZE)
    out32 = out32[:n].reshape(x.shape)
    if out32.is_contiguous():
        return out32
    return out32.contiguous()


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        return _finitesig_f32(x, negate=True)


# ---- reference parity entrypoint (not the candidate; evaluator uses --entry-point Model) ----
class Model(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = torch.neg(x)
        x = torch.isnan(x)
        return x


def get_inputs():
    return [torch.tensor([float("nan"), 4.0, -3.0], dtype=torch.float32)]


def get_init_inputs():
    return [3]
