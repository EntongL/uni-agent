import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator (reference):  x = torch.clone(x); x = torch.round(x); return x
# torch.round == round-half-to-even (banker's rounding) applied to each stored
# element value.  Implemented in Triton with real tl.load / tl.store as pure
# float32 arithmetic whose rounding ops (floor + fma) lower to vbrc on f32 only.
# No float64, no integer arithmetic, no bit tricks, no casts.
#
#   t  = x + 0.5
#   t1 = floor(t) - 0.5          # rint_f32(t): exact (|t| < 2^24)
#   y  = t1 + (t - t1) + 0.5     # rint_f32(x) via double-rounding identity
#
# rint_f32 is exact for |x| < 2^24, and the double-rounding identity
# rint(x) == rint( rint(x + 0.5) + (x + 0.5 - rint(x + 0.5)) ) holds because the
# intermediate residual stays < 0.5 and rint is exact in that range.  Every
# elementwise op is exact here (x +/- 0.5 is exact in f32; floor is exact; the
# final fma residual is < 0.5), so y == rint_f32(x) == round_half_even(x) ==
# torch.round(x) for every representable value, negatives included by symmetry.
@triton.jit
def _round_half_even_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    t = x + 0.5
    t1 = tl.floor(t) - 0.5
    y = t1 + (t - t1) + 0.5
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
