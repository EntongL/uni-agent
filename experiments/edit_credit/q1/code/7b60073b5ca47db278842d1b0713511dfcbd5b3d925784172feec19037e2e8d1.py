import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _trunc_toward_zero(v):
    # trunc toward zero built from floor/ceil primitives only.
    return tl.where(v >= 0, tl.floor(v), tl.ceil(v))


@triton.jit
def _c_fmod(x, d):
    # IEEE/C fmod(x, d) = x - trunc(x/d)*d ; sign of result follows dividend.
    return x - _trunc_toward_zero(x / d) * d


@triton.jit
def _fmod_any_kernel(X, OUT, divisor, tolerance, n_elements, BLOCK_SIZE: tl.constexpr):
    # Single program loops over tiles of X, computing any(fmod(X, divisor) > tolerance)
    found = tl.zeros((), dtype=tl.int1)
    block_start = 0
    while block_start < n_elements:
        offs = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask)
        fx = _c_fmod(x, divisor)
        cond = (fx > tolerance) & mask
        if tl.max(tl.where(cond, 1, 0), 0):
            found = tl.full((), 1, tl.int1)
        block_start += BLOCK_SIZE
    tl.store(OUT, found)


class ModelNew(nn.Module):
    def __init__(self, divisor, tolerance):
        super().__init__()
        self.divisor = divisor
        self.tolerance = tolerance

    def forward(self, x):
        n_elements = x.numel()
        out = torch.empty((), device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 1024
        _fmod_any_kernel[(1,)](x, out, self.divisor, self.tolerance, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
