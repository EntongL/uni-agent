import torch
import torch.nn as nn
import triton
import triton.language as tl


# torch.round == torch.round_half_to_even (banker's rounding, round-half-to-even).
# The only elementwise case where plain half-up differs is when the fractional
# part is exactly 0.5; there we round to the nearest EVEN integer.  For all other
# values (including the 0.4999999... case that never reaches the exact 0.5
# branch) plain half-up already matches round-half-to-even.
@triton.jit
def _round_half_even_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    xr = x.to(tl.float64)
    base = tl.floor(xr)
    frac = xr - base
    is_half = (frac == 0.5) & mask
    base_i = base.to(tl.int64)
    # banker: when frac == 0.5, go to the even neighbour of {base, base+1}
    base_parity = base_i & 1
    # if base is odd, base+1 is even -> round up; else round down to base
    up = (base_parity == 1) & is_half
    rounded = tl.where(up, base_i + 1, base_i)
    # non-half case: half-up
    hu = tl.where(frac >= 0.5, base_i + 1, base_i)
    rounded = tl.where(is_half, rounded, hu)
    y = rounded.to(xr.dtype)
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
