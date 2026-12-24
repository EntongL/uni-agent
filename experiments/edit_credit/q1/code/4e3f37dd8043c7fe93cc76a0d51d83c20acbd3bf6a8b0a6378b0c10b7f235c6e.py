import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bankers_round(x):
    # IEEE round-half-to-even, matching torch.round (roundf) bit-for-bit.
    # r = floor(x + 0.5); if x is an exact .5 tie, r - floor(x) is odd and we
    # subtract 1 to move to the even integer.  All ops stay exact in float32.
    f = tl.floor(x)
    r = tl.floor(x + 0.5)
    return r - ((r - f) & 1)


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

    val = _bankers_round(x / rd) * rd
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
