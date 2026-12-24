import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:  x = torch.clone(x); x = torch.round(x); return x
# torch.round == round-half-to-even (banker's rounding, RNE) of each stored value.
#
# torch.round rounds each element independently, so a single-element rounding
# primitive is exact regardless of any cross-element SIMD vectorization.  We
# therefore implement RNE for the full float32 domain using only IEEE-754 f64
# integer arithmetic, so the result is bit-exact with torch.round and needs no
# transcendental / vendor round-to-int instruction (which differs across
# backends -- e.g. CUDA libdevice round = RNE, Ascend round = round-half-away).
#
# For a float32 value x (exactly representable as float64, no conversion loss):
#   n   = i64(x)                     exact, no rounding (|x| < 2^52, finite)
#   d   = f64(x) - f64(n)            exact (f64 has a 2^-52 ulp; both |x|,|n|<2^23
#                                    => f64(x-n) equals the true difference)
#   n-1 <= x <= n+1, so d in [-0.5, 0.5].  RNE keeps n except when x is exactly
#   n+0.5 (-> n+1 iff n odd) or exactly n-0.5 (-> n-1 iff n even):
#       d = +0.5 -> n + (n & 1)
#       d = -0.5 -> n - ((n & 1) ^ 1)
#       else     -> n
# (x & 1) as an integer equals |x| & 1, so parity is handled exactly with no
# float-bit extraction.  The only rounding ops left are f64->f32 stores of
# integers that are always exact, and the trivial 0/1 -> f64 conversions.
@triton.jit
def _round_half_even_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xf = tl.load(X + offs, mask=mask)
    x = xf.to(tl.float64)

    n = x.to(tl.int64)                      # exact: |x| < 2^52, finite
    d = x - n.to(tl.float64)                # exact difference, d in [-0.5, 0.5]
    parity = n & 1                          # == |x| & 1

    is_pos = d == 0.5
    is_neg = d == -0.5
    adj = tl.where(is_pos, parity,
                   tl.where(is_neg, (parity ^ 1), 0))
    r = n + adj                             # int64 RNE result, |r| < 2^23
    y = r.to(tl.float64).to(tl.float32)     # exact integer -> f32

    tl.store(Y + offs, y, mask=mask)


def _launch(x):
    y = torch.empty_like(x)
    n_elements = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _round_half_even_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return y


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        return _launch(x)
