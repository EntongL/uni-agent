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
    # Each program handles one (batch, channel) plane.
    b = tl.program_id(0)
    c = tl.program_id(1)

    # Plane base offset in the input tensor (NCHW layout)
    plane_base = (b * channels + c) * height * width

    # Accumulate sum of squares over the whole plane (for normalization).
    # The output plane is a rolled version of the input plane, so the set of
    # values is identical; sum of squares is the same.
    ssq = tl.zeros((), dtype=tl.float32)
    for h0 in range(0, height, BLOCK):
        h = h0 + tl.arange(0, BLOCK)
        h_mask = h < height
        for w0 in range(0, width, BLOCK):
            w = w0 + tl.arange(0, BLOCK)
            w_mask = w < width
            mask = h_mask[:, None] & w_mask[None, :]
            # source index for output (h, w) after roll by (shift_h, shift_w)
            src_h = ((h - shift_h) % height)[:, None]
            src_w = ((w - shift_w) % width)[None, :]
            src_off = plane_base + src_h * width + src_w
            vals = tl.load(x_ptr + src_off, mask=mask, other=0.0)
            ssq += tl.sum(vals * vals)

    norm = tl.rsqrt(ssq)

    # Write normalized rolled values.
    for h0 in range(0, height, BLOCK):
        h = h0 + tl.arange(0, BLOCK)
        h_mask = h < height
        for w0 in range(0, width, BLOCK):
            w = w0 + tl.arange(0, BLOCK)
            w_mask = w < width
            mask = h_mask[:, None] & w_mask[None, :]
            src_h = ((h - shift_h) % height)[:, None]
            src_w = ((w - shift_w) % width)[None, :]
            src_off = plane_base + src_h * width + src_w
            vals = tl.load(x_ptr + src_off, mask=mask, other=0.0)
            out_h = h[:, None]
            out_w = w[None, :]
            out_off = plane_base + out_h * width + out_w
            tl.store(out_ptr + out_off, vals * norm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch_size, channels, height, width = x.shape
        shift_h, shift_w = self.shift_amount
        grid = (batch_size, channels)
        _roll_normalize_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            shift_h, shift_w,
            BLOCK=32,
        )
        return out
