import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rhe(x):
    # round-half-to-even for fp32 (matches torch.round), exact via bit ops
    b = x.to(tl.int32, bitcast=True)
    t = b + 0x7FFFFF + ((b >> 23) & 1)
    r = t & ~0x7FFFFF
    return r.to(tl.float32, bitcast=True)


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
    total = B * C * H * W

    H2 = H + pad_top + pad_bottom
    W2 = W + pad_left + pad_right

    o0 = offs // (C * H2 * W2)
    rem = offs % (C * H2 * W2)
    o1 = rem // (H2 * W2)
    rem = rem % (H2 * W2)
    o2 = rem // W2
    o3 = rem % W2

    i2 = o2 - pad_top
    i3 = o3 - pad_left

    inb = (i2 >= 0) & (i2 < H) & (i3 >= 0) & (i3 < W)
    xidx = ((o0 * C + o1) * H + i2) * W + i3
    x = tl.load(X + xidx, mask=inb, other=0.0)
    val = tl.where(inb, x, 0.0)
    val = _rhe(val * (1.0 / rd)) * rd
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
