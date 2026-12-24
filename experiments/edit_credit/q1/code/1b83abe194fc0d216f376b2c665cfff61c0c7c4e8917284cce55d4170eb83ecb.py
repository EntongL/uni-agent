import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_normalize_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    shift_h, shift_w,
    BLOCK: tl.constexpr,
):
    # Each program handles a tile of (h, w) positions for one batch.
    # Normalization is along dim=1 (channels), so for each (b, h, w) we
    # normalize across all channels.
    b = tl.program_id(0)
    pid = tl.program_id(1)

    spatial = height * width
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    pos_mask = pos < spatial

    h = pos // width
    w = pos % width

    src_h = (h - shift_h) % height
    src_w = (w - shift_w) % width

    # channels is small (3); load each channel separately to keep block small
    c0_off = ((b * channels + 0) * height + src_h) * width + src_w
    c1_off = ((b * channels + 1) * height + src_h) * width + src_w
    c2_off = ((b * channels + 2) * height + src_h) * width + src_w

    v0 = tl.load(x_ptr + c0_off, mask=pos_mask, other=0.0)
    v1 = tl.load(x_ptr + c1_off, mask=pos_mask, other=0.0)
    v2 = tl.load(x_ptr + c2_off, mask=pos_mask, other=0.0)

    ssq = v0 * v0 + v1 * v1 + v2 * v2
    norm = tl.rsqrt(ssq)

    out_h = h
    out_w = w
    o0_off = ((b * channels + 0) * height + out_h) * width + out_w
    o1_off = ((b * channels + 1) * height + out_h) * width + out_w
    o2_off = ((b * channels + 2) * height + out_h) * width + out_w

    tl.store(out_ptr + o0_off, v0 * norm, mask=pos_mask)
    tl.store(out_ptr + o1_off, v1 * norm, mask=pos_mask)
    tl.store(out_ptr + o2_off, v2 * norm, mask=pos_mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size, channels, height, width = x.shape
        shift_h, shift_w = self.shift_amount
        spatial = height * width
        BLOCK = 32
        num_blocks = (spatial + BLOCK - 1) // BLOCK
        grid = (batch_size, num_blocks)
        _roll_normalize_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            shift_h, shift_w,
            BLOCK=BLOCK,
        )
        return out
