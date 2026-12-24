import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_divisor(x, divisor):
    # Round x to the nearest multiple of divisor (round-half-away-from-zero),
    # built from arithmetic and comparison only.  t = x/divisor, f = floor(t),
    # frac = t - f in [0,1); frac > 0.5  <=>  frac + frac > 1.
    t = x / divisor
    f = tl.floor(t)
    frac = t - f
    carry = (frac + frac) > 1.0
    sgn = tl.where(x < 0.0, -1.0, 1.0)
    r = f + sgn * tl.where(carry, 1.0, 0.0)
    return r * divisor


@triton.jit
def _pad_round_kernel(
    x_ptr, y_ptr,
    B, C, H, W, H_out, W_out,
    left, right, top, bottom,
    divisor,
    BLOCK: tl.constexpr,
):
    # One program handles one output row (b, c, h); the width axis is a tile.
    pid = tl.program_id(0)
    h = pid // W_out
    c = h // H_out
    b = c // C

    sh = h - top
    sw0 = -left
    valid = (sh >= 0) & (sh < H)

    x_base = x_ptr + (((b * C + c) * H + sh) * W)
    y_base = y_ptr + ((pid * W_out) + sw0)

    offs = tl.arange(0, BLOCK)
    w = offs + sw0
    mask = (offs < W_out) & (w >= 0) & (w < W)

    x = tl.load(x_base + w, mask=mask, other=0.0)
    y = _round_divisor(x, divisor)
    tl.store(y_base + offs, y, mask=(offs < W_out))


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = tuple(pad_width)
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        B, C, H, W = x.shape
        left, right, top, bottom = self.pad_width
        divisor = self.rounding_divisor
        H_out = H + top + bottom
        W_out = W + left + right
        y = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK = triton.next_power_of_2(W_out)
        grid = (B * C * H_out,)
        _pad_round_kernel[grid](
            x, y, B, C, H, W, H_out, W_out,
            left, right, top, bottom,
            divisor, BLOCK=BLOCK,
        )
        return y
