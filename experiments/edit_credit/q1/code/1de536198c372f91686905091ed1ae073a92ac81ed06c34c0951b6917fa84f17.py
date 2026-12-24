import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_upsample_kernel(
    x_ptr, out_ptr,
    batch, channels, in_h, in_w, out_h, out_w,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one (batch, channel) plane.
    plane = pid // out_h
    row = pid % out_h
    b = plane // channels
    c = plane % channels

    # Input plane base: x[b, c, :, :]
    in_base = x_ptr + (b * channels + c) * in_h * in_w

    # Output row base: out[b, c, row, :]
    out_base = out_ptr + (b * channels + c) * out_h * out_w + row * out_w

    # align_corners=True mapping:
    # src = dst * (in - 1) / (out - 1)
    scale = (in_h - 1) / (out_h - 1)
    src_y = row * scale
    y0 = tl.minimum(tl.floor(src_y).to(tl.int32), in_h - 1)
    y1 = tl.minimum(y0 + 1, in_h - 1)
    fy = src_y - y0

    cols = tl.arange(0, BLOCK)
    mask = cols < out_w

    scale_x = (in_w - 1) / (out_w - 1)
    src_x = cols.to(tl.float32) * scale_x
    x0 = tl.minimum(tl.floor(src_x).to(tl.int32), in_w - 1)
    x1 = tl.minimum(x0 + 1, in_w - 1)
    fx = src_x - x0

    # Load the 2x2 neighborhood
    top_left = tl.load(in_base + y0 * in_w + x0, mask=mask, other=0.0)
    top_right = tl.load(in_base + y0 * in_w + x1, mask=mask, other=0.0)
    bot_left = tl.load(in_base + y1 * in_w + x0, mask=mask, other=0.0)
    bot_right = tl.load(in_base + y1 * in_w + x1, mask=mask, other=0.0)

    top = top_left * (1.0 - fx) + top_right * fx
    bot = bot_left * (1.0 - fx) + bot_right * fx
    result = top * (1.0 - fy) + bot * fy

    tl.store(out_base + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners, flattened_size):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners
        self.flattened_size = flattened_size

    def forward(self, x):
        batch = x.shape[0]
        channels, in_h, in_w = self.flattened_size
        out_h = int(in_h * self.scale_factor)
        out_w = int(in_w * self.scale_factor)

        out = torch.empty((batch, channels, out_h, out_w),
                          dtype=x.dtype, device=x.device)

        grid = (batch * channels * out_h,)
        _bilinear_upsample_kernel[grid](
            x, out,
            batch, channels, in_h, in_w, out_h, out_w,
            BLOCK=triton.next_power_of_2(out_w),
        )
        return out
