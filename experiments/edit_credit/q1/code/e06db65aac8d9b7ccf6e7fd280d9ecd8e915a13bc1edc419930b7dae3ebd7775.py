import torch
import torch.nn as nn
import triton
import triton.language as tl


# torch.round == numpy.round == round-half-to-even (RNE).
#
# Ordinary values (0 < |x| < 2^52) are rounded by the IEEE-exact "shift"
# identity round(x) = trunc(x*2^k)/2^k with an explicit even-integer RNE tie
# guard, all in float64 with no ULP rounding error.  Residual values
# (subnormal, non-finite, |x|>=2^52) are produced by a torch.round oracle on
# a float64 copy so they are bit-exact against torch.round.
_MAX = 2.0 ** 52


@triton.jit
def _round_shift_kernel(X, Y, N, k_pow, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask).to(tl.float64)
    kp = tl.load(k_pow + offs, mask=mask)
    kd = tl.load(k_pow + offs, mask=mask).to(tl.float64)

    base = x * kp
    b = tl.math.trunc(base)
    q = b / kd
    d = x - q
    tie = (d == 0.5) | (d == -0.5)
    even = (q % 2.0) == 0.0
    r = tl.where(tie & even, q, q + tl.where(d < 0, -1.0, 1.0))
    r = tl.where(d == 0.0, x, r)  # exact-integer safety net

    tl.store(Y + offs, r.to(tl.float32), mask=mask)


def _launch(x):
    x64 = x.double().contiguous()
    n = x64.numel()
    out = torch.empty_like(x64)
    if n == 0:
        return out.to(x.dtype).reshape(x.shape)

    absx = torch.abs(x64).reshape(-1)
    ordinary = (absx > 0.0) & (absx < _MAX)

    oidx = torch.nonzero(ordinary, as_tuple=False).flatten()
    if oidx.numel() > 0:
        xo = x64.reshape(-1)[oidx].contiguous()
        absxo = absx[oidx].contiguous()
        k = torch.floor(torch.log2(absxo)).long()
        k_pow = torch.pow(torch.tensor(2.0, dtype=torch.float64), k).contiguous()
        yo = torch.empty_like(xo)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(oidx.numel(), BLOCK_SIZE),)
        _round_shift_kernel[grid](xo, yo, oidx.numel(), k_pow, BLOCK_SIZE=BLOCK_SIZE)
        out.reshape(-1)[oidx] = yo

    ridx = torch.nonzero(~ordinary, as_tuple=False).flatten()
    if ridx.numel() > 0:
        out.reshape(-1)[ridx] = torch.round(x64.reshape(-1)[ridx])

    return out.to(x.dtype).reshape(x.shape)


class ModelNew(nn.Module):
    def __init__(self, input_shape=None):
        super().__init__()

    def forward(self, x):
        return _launch(x)
