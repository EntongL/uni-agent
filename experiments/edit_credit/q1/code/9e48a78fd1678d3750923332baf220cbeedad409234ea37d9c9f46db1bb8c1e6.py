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

    # Total spatial positions per batch
    spatial = height * width
    # Tile of spatial positions
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    pos_mask = pos < spatial

    h = pos // width
    w = pos % width

    # Source indices after roll
    src_h = (h - shift_h) % height
    src_w = (w - shift_w) % width

    # Load all channels for this tile: shape [BLOCK, channels]
    # x layout: NCHW -> offset = ((b * C + c) * H + h) * W + w
    c = tl.arange(0, 32)  # power of 2 >= channels
    c_mask = c < channels
    # src offset: [BLOCK, 32]
    src_off = ((b * channels + c[None, :]) * height + src_h[:, None]) * width + src_w[:, None]
    mask = pos_mask[:, None] & c_mask[None, :]
    vals = tl.load(x_ptr + src_off, mask=mask, other=0.0)

    # Normalize across channels (dim=1)
    ssq = tl.sum(vals * vals, axis=1)  # [BLOCK]
    norm = tl.rsqrt(ssq)  # [BLOCK]
    result = vals * norm[:, None]

    # Store: out layout NCHW
    out_off = ((b * channels + c[None, :]) * height + h[:, None]) * width + w[:, None]
    tl.store(out_ptr + out_off, result, mask=mask)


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
        BLOCK = 64
        num_blocks = (spatial + BLOCK - 1) // BLOCK
        grid = (batch_size, num_blocks)
        _roll_normalize_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            shift_h, shift_w,
            BLOCK=BLOCK,
        )
        return out
