import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_normalize_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    shift_c, shift_h,
    BLOCK: tl.constexpr,
):
    # x layout: NCHW
    # roll: shift_c along dim1 (channels), shift_h along dim2 (height)
    # output[b, c, h, w] = input[b, (c - shift_c) % C, (h - shift_h) % H, w]
    # normalize along dim=1 (channels): for each (b, h, w), divide by L2 norm over c
    b = tl.program_id(0)
    pid = tl.program_id(1)

    spatial = height * width
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    pos_mask = pos < spatial

    h = pos // width
    w = pos % width

    src_h = (h - shift_h) % height

    # For each output channel c, source channel is (c - shift_c) % channels
    # channels = 3
    c0_src = (0 - shift_c) % channels
    c1_src = (1 - shift_c) % channels
    c2_src = (2 - shift_c) % channels

    # Load: x[b, src_c, src_h, w]
    # offset = ((b * C + src_c) * H + src_h) * W + w
    o0 = ((b * channels + c0_src) * height + src_h) * width + w
    o1 = ((b * channels + c1_src) * height + src_h) * width + w
    o2 = ((b * channels + c2_src) * height + src_h) * width + w

    v0 = tl.load(x_ptr + o0, mask=pos_mask, other=0.0)
    v1 = tl.load(x_ptr + o1, mask=pos_mask, other=0.0)
    v2 = tl.load(x_ptr + o2, mask=pos_mask, other=0.0)

    ssq = v0 * v0 + v1 * v1 + v2 * v2
    norm = tl.rsqrt(ssq)

    # Store: out[b, c, h, w]
    s0 = ((b * channels + 0) * height + h) * width + w
    s1 = ((b * channels + 1) * height + h) * width + w
    s2 = ((b * channels + 2) * height + h) * width + w

    tl.store(out_ptr + s0, v0 * norm, mask=pos_mask)
    tl.store(out_ptr + s1, v1 * norm, mask=pos_mask)
    tl.store(out_ptr + s2, v2 * norm, mask=pos_mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size, channels, height, width = x.shape
        shift_c, shift_h = self.shift_amount
        spatial = height * width
        BLOCK = 32
        num_blocks = (spatial + BLOCK - 1) // BLOCK
        grid = (batch_size, num_blocks)
        _roll_normalize_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            shift_c, shift_h,
            BLOCK=BLOCK,
        )
        return out
