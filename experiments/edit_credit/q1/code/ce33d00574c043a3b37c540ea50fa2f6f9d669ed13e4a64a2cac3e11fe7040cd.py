import torch
import triton
import triton.language as tl


# Correct trig constants. Must be tl.constexpr to be visible inside @triton.jit.
_PI = tl.constexpr(3.14159265358979323846)
_HALF_PI = tl.constexpr(1.57079632679489661923)
_QUARTER_PI = tl.constexpr(0.78539816339744830962)

# atan(u) for |u| <= 0.5 via odd Taylor/Horner: atan(u) = u * P(u^2),
# P(z) = sum_{k=0}^{9} (-1)^k/(2k+1) * z^k.  Max truncation err on [0,0.5] ~ 4e-9.
# Horner coefficients c_k = (-1)^k/(2k+1), applied highest->lowest.
_C9 = tl.constexpr(1.0 / 19.0)
_C8 = tl.constexpr(-1.0 / 17.0)
_C7 = tl.constexpr(1.0 / 15.0)
_C6 = tl.constexpr(-1.0 / 13.0)
_C5 = tl.constexpr(1.0 / 11.0)
_C4 = tl.constexpr(-1.0 / 9.0)
_C3 = tl.constexpr(1.0 / 7.0)
_C2 = tl.constexpr(-1.0 / 5.0)
_C1 = tl.constexpr(1.0 / 3.0)
_C0 = tl.constexpr(1.0)


@triton.jit
def _atan_small(u):
    # u in [-0.5, 0.5]; returns atan(u)
    u2 = u * u
    acc = _C9
    acc = acc * u2 + _C8
    acc = acc * u2 + _C7
    acc = acc * u2 + _C6
    acc = acc * u2 + _C5
    acc = acc * u2 + _C4
    acc = acc * u2 + _C3
    acc = acc * u2 + _C2
    acc = acc * u2 + _C1
    acc = acc * u2 + _C0
    return u * acc


@triton.jit
def _atan_general(t):
    # t any real; returns atan(t).
    neg = t < 0
    a = tl.where(neg, -t, t)          # |t|
    # Reduce |t| to a core in [-0.5, 0.5] plus an additive constant, one poly eval.
    # Case A: a <= 0.5            -> core=a,            atan_pos = poly(a)
    # Case B: 0.5 < a <= 1        -> core=(a-1)/(a+1),  atan_pos = pi/4 + poly(core)
    # Case C: a > 1               -> atan(|t|)=pi/2 - atan(1/a); reduce b=1/a in (0,1)
    #        C1: b<=0.5 (a>=2)    -> core=b,            inner_add=0
    #        C2: b>0.5  (1<a<2)   -> core=(b-1)/(b+1),  inner_add=pi/4
    b = 1.0 / a                        # guarded: masked by where; a>0 in practice
    b_hi = b > 0.5
    coreC = tl.where(b_hi, (b - 1.0) / (b + 1.0), b)
    addC_inner = tl.where(b_hi, _QUARTER_PI, 0.0)
    atan_pos_C = _HALF_PI - (addC_inner + _atan_small(coreC))

    coreB = (a - 1.0) / (a + 1.0)
    atan_pos_B = _QUARTER_PI + _atan_small(coreB)

    atan_pos_A = _atan_small(a)

    inA = a <= 0.5
    inB = (a > 0.5) & (a <= 1.0)
    atan_pos = tl.where(inA, atan_pos_A, tl.where(inB, atan_pos_B, atan_pos_C))
    return tl.where(neg, -atan_pos, atan_pos)


@triton.jit
def _acos_log2_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask, other=0.0)

    # clamp x into (-1, 1) interior only as an out-of-domain guard; no-op for |x|<=0.7
    xc = tl.minimum(tl.maximum(x, -0.9999999403953552), 0.9999999403953552)
    one_minus_x2 = 1.0 - xc * xc
    t = xc / tl.sqrt(one_minus_x2)
    asin_x = _atan_general(t)
    acos_x = _HALF_PI - asin_x
    acos_x = tl.maximum(acos_x, 1e-30)   # keep strictly positive for log2
    y = tl.log2(acos_x)
    tl.store(OUT + block_offset, y, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _acos_log2_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
