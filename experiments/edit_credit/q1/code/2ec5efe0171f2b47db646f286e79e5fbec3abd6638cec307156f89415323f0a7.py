import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    x_ptr, out_ptr,
    # input spatial dims
    in_h, in_w,
    # padding amounts
    pad_left, pad_right, pad_top, pad_bottom,
    # channels
    C,
    rounding_divisor,
    BLOCK: tl.constexpr,
):
    # Each program handles one (batch, channel) plane.
    pid = tl.program_id(0)
    batch = pid // C
    channel = pid % C

    # Output spatial dims
    out_w = in_w + pad_left + pad_right
    out_h = in_h + pad_top + pad_bottom

    # Base pointer for this (batch, channel) in input
    # input layout: [batch, C, H, W]
    in_base = x_ptr + (batch * C + channel) * in_h * in_w
    # output layout: [batch, C, out_h, out_w]
    out_base = out_ptr + (batch * C + channel) * out_h * out_w

    # Iterate over output rows
    for out_row in range(0, out_h):
        in_row = out_row - pad_top
        row_valid = (in_row >= 0) & (in_row < in_h)
        # Iterate over output columns in blocks
        for out_col_start in range(0, out_w, BLOCK):
            out_col = out_col_start + tl.arange(0, BLOCK)
            col_mask = out_col < out_w
            in_col = out_col - pad_left
            # Load: valid where row_valid and col in input range
            load_mask = col_mask & row_valid & (in_col >= 0) & (in_col < in_w)
            vals = tl.load(in_base + in_row * in_w + in_col, mask=load_mask, other=0.0)
            # Round
            rounded = tl.math.round(vals / rounding_divisor) * rounding_divisor
            tl.store(out_base + out_row * out_w + out_col, rounded, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        pad_left, pad_right, pad_top, pad_bottom = self.pad_width
        batch, C, in_h, in_w = x.shape
        out_w = in_w + pad_left + pad_right
        out_h = in_h + pad_top + pad_bottom
        out = torch.empty((batch, C, out_h, out_w), device=x.device, dtype=x.dtype)

        grid = (batch * C,)
        BLOCK = 256
        _pad_round_kernel[grid](
            x, out,
            in_h, in_w,
            pad_left, pad_right, pad_top, pad_bottom,
            C,
            self.rounding_divisor,
            BLOCK=BLOCK,
        )
        return out
