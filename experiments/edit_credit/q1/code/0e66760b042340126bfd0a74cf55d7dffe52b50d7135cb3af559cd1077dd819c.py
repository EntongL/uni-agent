import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rint_half_even(x):
    # IEEE round-half-to-even (banker's rounding), matching torch.round.
    fl = tl.floor(x)
    fr = tl.ceil(x)
    dlo = x - fl
    dhi = fr - x
    # strict closer endpoint wins
    out = tl.where(dlo < dhi, fl, fr)
    # exact tie (x exactly half between two integers): pick the even integer
    tie = (dlo == dhi) & (dlo > 0)
    lo_even = (fl == tl.floor(fl / 2.0) * 2.0)
    hi_even = (fr == tl.floor(fr / 2.0) * 2.0)
    out = tl.where(tie & lo_even, fl, out)
    out = tl.where(tie & (~lo_even) & hi_even, fr, out)
    # keep non-finite (nan/inf) as-is
    out = tl.where(x == x, out, x)
    return out


@triton.jit
def _round_half_even_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    xv = tl.load(X + offs, mask=mask)
    r = _rint_half_even(xv)
    tl.store(Y + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

    def forward(self, x):
        # Allocate a fresh output buffer; the Triton kernel writes rounded
        # values into it. The input is never mutated and is not cloned here.
        out = torch.empty_like(x)
        n = x.numel()
        if n == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _round_half_even_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
