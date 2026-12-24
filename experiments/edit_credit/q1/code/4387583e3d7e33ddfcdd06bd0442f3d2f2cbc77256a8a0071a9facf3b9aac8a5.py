import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_int_exp_kernel(Xp, Op, N, base_f, K: tl.constexpr, MAXB: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(Xp + offs, mask=mask)
    ax = tl.abs(x)
    KA = tl.abs(K)
    # pow-by-squaring of |x|^|K|, sign applied by parity of K
    result = tl.full_like(ax, 1.0, tl.float32)
    b = ax
    for i in tl.static_range(MAXB):
        bit = (KA >> i) & 1
        if bit:
            result = result * b
        b = b * b
    neg_base = (x < 0)
    odd_mag = (KA % 2) == 1
    neg_sign = neg_base & odd_mag
    val = tl.where(neg_sign, -result, result)
    if K < 0:
        # x^K = 1 / x^|K| ; 0^neg handled by torch as inf, replicate via reciprocal (0 -> inf)
        val = tl.where(val == 0.0, float("inf"), 1.0 / val)
    outp = tl.math.exp(val * base_f)
    tl.store(Op + offs, outp, mask=mask)


@triton.jit
def _pow_float_exp_kernel(Xp, Op, N, exponent_f, base_f, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(Xp + offs, mask=mask)
    # torch float pow semantics: x<0 and non-integer exp -> NaN; else exp(exp*ln|x|) with sign for integer-valued handled by caller
    p = tl.math.exp(exponent_f * tl.math.log(tl.where(x == 0.0, float("-inf"), x)))
    outp = tl.math.exp(p * base_f)
    tl.store(Op + offs, outp, mask=mask)


def _is_int_valued(v):
    try:
        fv = float(v)
    except Exception:
        return False
    if fv != fv or fv in (float("inf"), float("-inf")):
        return False
    return fv == int(fv) and abs(fv) < (1 << 30)


class ModelNew(nn.Module):
    def __init__(self, input_size, exponent, base):
        super().__init__()
        self.input_data = nn.Parameter(torch.randn(input_size))
        self.exponent = exponent
        self.base = base
        self._input_size = input_size
        self._exp_int = None
        if _is_int_valued(exponent):
            kk = int(float(exponent))
            self._exp_int = kk
            self._maxb = max(1, kk.bit_length())

    def forward(self, x):
        inp = self.input_data
        N = inp.numel()
        out = torch.empty(N, dtype=torch.float32, device=inp.device)
        base_f = float(self.base)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        if self._exp_int is not None:
            _pow_int_exp_kernel[(grid,)](inp, out, N, base_f,
                                         K=self._exp_int, MAXB=self._maxb,
                                         BLOCK_SIZE=BLOCK_SIZE)
        else:
            _pow_float_exp_kernel[(grid,)](inp, out, N, float(self.exponent), base_f,
                                           BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(inp)
