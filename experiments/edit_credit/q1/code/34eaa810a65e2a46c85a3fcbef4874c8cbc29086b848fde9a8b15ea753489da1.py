import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_normalize_kernel(
    x_ptr, out_ptr,
    height, width,
    SHIFT_C: tl.constexpr,
    SHIFT_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # x layout: NCHW, channels=3
    # torch.roll(x, shifts=(SHIFT_C, SHIFT_H), dims=(1, 2)):
    #   out[b, c, h, w] = x[b, (c - SHIFT_C) % 3, (h - SHIFT_H) % H, w]
    # then F.normalize(x, p=2, dim=1): divide each (b, h, w) by L2 norm over 3 channels
    b = tl.program_id(0)
    ph = tl.program_id(1)
    pw = tl.program_id(2)

    h0 = ph * BLOCK_H
    w0 = pw * BLOCK_W

    h = h0 + tl.arange(0, BLOCK_H)
    w = w0 + tl.arange(0, BLOCK_W)
    h_mask = h < height
    w_mask = w < width
    mask = h_mask[:, None] & w_mask[None, :]

    src_h = (h - SHIFT_H) % height

    # source channel for each output channel (channels=3), computed at compile time
    c0_src = (0 - SHIFT_C) % 3
    c1_src = (1 - SHIFT_C) % 3
    c2_src = (2 - SHIFT_C) % 3

    base = b * 3 * height * width
    o0 = base + c0_src * height * width + src_h[:, None] * width + w[None, :]
    o1 = base + c1_src * height * width + src_h[:, None] * width + w[None, :]
    o2 = base + c2_src * height * width + src_h[:, None] * width + w[None, :]

    v0 = tl.load(x_ptr + o0, mask=mask, other=0.0)
    v1 = tl.load(x_ptr + o1, mask=mask, other=0.0)
    v2 = tl.load(x_ptr + o2, mask=mask, other=0.0)

    # Match F.normalize: x / norm, using a precise sqrt (not the fast rsqrt).
    ssq = v0 * v0 + v1 * v1 + v2 * v2
    norm = tl.math.sqrt(ssq)

    s0 = base + 0 * height * width + h[:, None] * width + w[None, :]
    s1 = base + 1 * height * width + h[:, None] * width + w[None, :]
    s2 = base + 2 * height * width + h[:, None] * width + w[None, :]

    tl.store(out_ptr + s0, v0 / norm, mask=mask)
    tl.store(out_ptr + s1, v1 / norm, mask=mask)
    tl.store(out_ptr + s2, v2 / norm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size, channels, height, width = x.shape
        shift_c, shift_h = self.shift_amount
        BLOCK_H = 8
        BLOCK_W = 8
        grid = (batch_size, height // BLOCK_H, width // BLOCK_W)
        _roll_normalize_kernel[grid](
            x, out,
            height, width,
            SHIFT_C=shift_c,
            SHIFT_H=shift_h,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
