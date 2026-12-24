import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_int_exp_kernel(Xp, Op, N, base_f, KA: tl.constexpr, KODD: tl.constexpr,
                        KNEG: tl.constexpr, MAXB: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # KA = abs(integer exponent) >= 0, all host-derived constexpr ints (no builtin calls in-kernel)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(Xp + offs, mask=mask)
    ax = tl.abs(x)
    # |x|^KA by host-unrolled pow-by-squaring; bit i of KA selected at trace time via constexpr shift/and
    result = ax * 0.0 + 1.0
    b = ax
    for i in tl.static_range(MAXB):
        bit = (KA >> i) & 1
        if bit:
            result = result * b
        b = b * b
    # sign of x^KA for negative base flips only when KA odd
    neg_base_odd = (x < 0) & KODD
    val = tl.where(neg_base_odd, -result, result)
    if KNEG:
        # x^K = 1 / x^|K| for negative integer K ; 0 base -> inf (matches torch), guard div-by-zero
        val = tl.where(result == 0.0, float("inf"), 1.0 / val)
        neg_base_odd_recip = (x < 0) & KODD
        val = tl.where(neg_base_odd_recip, -val, val)
    outp = tl.math.exp(val * base_f)
    tl.store(Op + offs, outp, mask=mask)


@triton.jit
def _pow_float_exp_kernel(Xp, Op, N, exponent_f, base_f, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(Xp + offs, mask=mask)
    # genuinely non-integer float exponent path: exp(exp*ln(x)); x<=0 handled by log domain (neg->nan as torch)
    lg = tl.math.log(tl.where(x > 0.0, x, tl.where(x == 0.0, float("-inf"), x)))
    p = tl.math.exp(exponent_f * lg)
    outp = tl.math.exp(p * base_f)
    tl.store(Op + offs, outp, mask=mask)


def _int_valued(v):
    try:
        fv = float(v)
    except Exception:
        return None
    if fv != fv or fv in (float("inf"), float("-inf")):
        return None
    iv = int(fv)
    if float(iv) != fv:
        return None
    if not (- (1 << 24) < iv < (1 << 24)):
        return None
    return iv


class ModelNew(nn.Module):
    def __init__(self, input_size, exponent, base):
        super().__init__()
        self.input_data = nn.Parameter(torch.randn(input_size))
        self.exponent = exponent
        self.base = base
        self._input_size = input_size
        self._ik = _int_valued(exponent)
        if self._ik is not None:
            KA = self._ik if self._ik >= 0 else -self._ik
            self._KA = KA
            self._KODD = (KA % 2) == 1
            self._KNEG = self._ik < 0
            self._MAXB = max(1, KA.bit_length())

    def forward(self, x):
        inp = self.input_data
        N = inp.numel()
        out = torch.empty(N, dtype=torch.float32, device=inp.device)
        base_f = float(self.base)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        if self._ik is not None:
            _pow_int_exp_kernel[(grid,)](inp, out, N, base_f,
                                         KA=self._KA, KODD=self._KODD, KNEG=self._KNEG,
                                         MAXB=self._MAXB, BLOCK_SIZE=BLOCK_SIZE)
        else:
            _pow_float_exp_kernel[(grid,)](inp, out, N, float(self.exponent), base_f,
                                           BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(inp)
