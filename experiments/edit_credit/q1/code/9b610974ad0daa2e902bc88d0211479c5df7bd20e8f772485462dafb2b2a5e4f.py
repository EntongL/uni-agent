import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_masked_fill_kernel(
    x_ptr, out_ptr,
    batch, in_channels, height, width,
    upscale_factor, shape_change_channels, channels_shrinking_factor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # total output elements
    out_h = height * upscale_factor
    out_w = width * upscale_factor
    out_channels = in_channels // (upscale_factor * upscale_factor)
    total = batch * out_channels * out_h * out_w

    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose idx: [batch, out_channels, out_h, out_w]
        b = idx // (out_channels * out_h * out_w)
        rem = idx % (out_channels * out_h * out_w)
        oc = rem // (out_h * out_w)
        rem2 = rem % (out_h * out_w)
        oh = rem2 // out_w
        ow = rem2 % out_w

        # input coords
        in_h = oh // upscale_factor
        in_w = ow // upscale_factor
        r = oh % upscale_factor
        c = ow % upscale_factor
        in_c = oc * (upscale_factor * upscale_factor) + r * upscale_factor + c

        x_val = tl.load(x_ptr + (b * in_channels + in_c) * height * width
                        + in_h * width + in_w, mask=mask, other=0.0)

        # masked_fill: where oc >= shape_change_channels -> masked_fill value (0.0)
        result = tl.where(oc < shape_change_channels, x_val, 0.0)
        result = result / channels_shrinking_factor

        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor, shape_change_channels, channels_shrinking_factor):
        super().__init__()
        self.upscale_factor = upscale_factor
        self.shape_change_channels = shape_change_channels
        self.channels_shrinking_factor = channels_shrinking_factor

    def forward(self, x):
        batch, in_channels, height, width = x.shape
        out_h = height * self.upscale_factor
        out_w = width * self.upscale_factor
        out_channels = in_channels // (self.upscale_factor * self.upscale_factor)
        out = torch.empty((batch, out_channels, out_h, out_w),
                          dtype=x.dtype, device=x.device)
        total = batch * out_channels * out_h * out_w
        BLOCK = 1024
        grid = (256,)
        _pixelshuffle_masked_fill_kernel[grid](
            x, out,
            batch, in_channels, height, width,
            self.upscale_factor, self.shape_change_channels,
            self.channels_shrinking_factor,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
