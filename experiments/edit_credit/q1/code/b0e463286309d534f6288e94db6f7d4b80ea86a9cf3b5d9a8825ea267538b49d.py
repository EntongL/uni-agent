import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    x_ptr, out_ptr,
    batch_size, in_channels, height, width,
    pad_left, pad_right, pad_top, pad_bottom,
    rounding_divisor,
    BLOCK: tl.constexpr,
):
    # Output dims
    out_h = height + pad_top + pad_bottom
    out_w = width + pad_left + pad_right
    out_c = in_channels
    out_total = batch_size * out_c * out_h * out_w

    # Loop over output elements in tiles
    for start in range(0, out_total, BLOCK * tl.num_programs(0)):
        idx = start + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < out_total

        # Decompose linear index into (b, c, oh, ow)
        ow = idx % out_w
        tmp = idx // out_w
        oh = tmp % out_h
        tmp = tmp // out_h
        c = tmp % out_c
        b = tmp // out_c

        # Map to input coords
        ih = oh - pad_top
        iw = ow - pad_left

        in_mask = mask & (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width)

        # Input linear index: b * in_channels * height * width + c * height * width + ih * width + iw
        in_idx = b * in_channels * height * width + c * height * width + ih * width + iw

        vals = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)
        vals = tl.round(vals / rounding_divisor) * rounding_divisor
        tl.store(out_ptr + idx, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        pad_left, pad_right, pad_top, pad_bottom = self.pad_width
        batch_size, in_channels, height, width = x.shape
        out_h = height + pad_top + pad_bottom
        out_w = width + pad_left + pad_right
        out = torch.empty(
            (batch_size, in_channels, out_h, out_w),
            dtype=x.dtype, device=x.device,
        )
        BLOCK = 4096
        grid = (256,)
        _pad_round_kernel[grid](
            x, out,
            batch_size, in_channels, height, width,
            pad_left, pad_right, pad_top, pad_bottom,
            self.rounding_divisor,
            BLOCK=BLOCK,
        )
        return out
