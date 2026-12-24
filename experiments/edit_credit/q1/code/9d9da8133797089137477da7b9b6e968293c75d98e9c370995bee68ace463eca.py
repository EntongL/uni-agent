import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    X, OUT,
    B, C, H, W,
    pad_left, pad_right, pad_top, pad_bottom,
    rd,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * (H + pad_top + pad_bottom) * (W + pad_left + pad_right)

    H2 = H + pad_top + pad_bottom
    W2 = W + pad_left + pad_right

    o0 = offs // (C * H2 * W2)
    rem = offs % (C * H2 * W2)
    o1 = rem // (H2 * W2)
    rem = rem % (H2 * W2)
    o2 = rem // W2
    o3 = rem % W2

    # Source coordinates (negative on the top/left pad edges).
    i2 = o2 - pad_top
    i3 = o3 - pad_left

    # Valid only inside the source extent: reject top/left (negative) and
    # right/bottom (>= H / >= W) pad edges so they map to zero.
    inb = (i2 >= 0) & (i2 < H) & (i3 >= 0) & (i3 < W)
    xidx = ((o0 * C + o1) * H + i2) * W + i3
    x = tl.load(X + xidx, mask=inb, other=0.0)

    # IEEE round-half-to-even (banker's), matching torch.round bit-for-bit.
    # r = floor(y + 0.5) is the nearest integer (half rounds up); d = r - floor(y)
    # is exactly 0 or 1, so d*d is a 0/1 indicator of the .5 tie case.  Subtracting
    # it sends an upward tie to the even neighbor, reproducing roundf.
    y = x / rd
    f = tl.floor(y)
    r = tl.floor(y + 0.5)
    d = r - f
    val = (r - d * d) * rd
    tl.store(OUT + offs, val, mask=offs < total)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        B, C, H, W = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_width
        rd = self.rounding_divisor
        H2 = H + pad_top + pad_bottom
        W2 = W + pad_left + pad_right
        out = torch.empty((B, C, H2, W2), dtype=x.dtype, device=x.device)
        total = B * C * H2 * W2
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_round_kernel[grid](
            x, out,
            B, C, H, W,
            pad_left, pad_right, pad_top, pad_bottom,
            rd,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
