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

    # Source indices wrap into range, so every loaded element is in-bounds.
    # Load WITHOUT a mask so all 3 channels contribute to the norm (a masked
    # load with other=0.0 would zero out wrap-around lanes and corrupt the norm).
    src_h = (h - SHIFT_H) % height
    base = b * 3 * height * width
    offs = src_h[:, None] * width + w[None, :]

    c0_src = (0 - SHIFT_C) % 3
    c1_src = (1 - SHIFT_C) % 3
    c2_src = (2 - SHIFT_C) % 3

    v0 = tl.load(x_ptr + base + c0_src * height * width + offs)
    v1 = tl.load(x_ptr + base + c1_src * height * width + offs)
    v2 = tl.load(x_ptr + base + c2_src * height * width + offs)

    # L2 norm over the 3 channels for each (h, w); precise sqrt to match F.normalize
    ssq = v0 * v0 + v1 * v1 + v2 * v2
    norm = tl.math.sqrt(ssq)

    out_base = b * 3 * height * width
    out_offs = h[:, None] * width + w[None, :]

    tl.store(out_ptr + out_base + 0 * height * width + out_offs, v0 / norm, mask=mask)
    tl.store(out_ptr + out_base + 1 * height * width + out_offs, v1 / norm, mask=mask)
    tl.store(out_ptr + out_base + 2 * height * width + out_offs, v2 / norm, mask=mask)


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
