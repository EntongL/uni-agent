import torch
import torch.nn as nn
import triton
import triton.language as tl


# Round-to-nearest-even (banker's rounding), matching torch.round / np.round.
# For a float value v:
#   lower = floor(|v|), upper = ceil(|v|), frac = |v| - lower.
#   frac < 0.5  -> lower
#   frac > 0.5  -> upper
#   frac == 0.5 -> the even neighbour (lower if lower is even else upper)
# Reconstruct the sign afterwards.
@triton.jit
def _round_rne_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x = tl.load(X + offs, mask=mask)

    v = x
    pos = tl.where(v >= 0, v, -v)        # |v|
    fl = tl.floor(pos)                   # floor(|v|)
    frac = pos - fl                       # fractional part of |v|
    r_up = fl + 1                         # ceil(|v|)

    # even neighbour when frac == 0.5: lower if lower even, else upper
    mag = tl.where(fract < 0.5, fl, tl.where(fract > 0.5, r_up, tl.where(fl % 2 == 0, fl, r_up)))

    rounded = tl.where(v < 0, -mag, mag)

    tl.store(Y + offs, rounded, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape=None):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _round_rne_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
