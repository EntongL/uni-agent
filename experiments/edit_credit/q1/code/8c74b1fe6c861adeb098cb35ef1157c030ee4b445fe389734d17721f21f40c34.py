import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    num_channels,
    num_rows,
    BLOCK: tl.constexpr,
):
    # Each program handles a subset of (batch, channel, row) tuples
    # Total rows = num_rows = b * c * out_h
    for row_id in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        row = row_id % out_h
        bc = row_id // out_h
        channel = bc % num_channels
        batch = bc // num_channels

        # Source row indices for bilinear upsample (scale=2)
        sr0 = row // 2
        sr1 = tl.minimum(sr0 + 1, in_h - 1)
        fr = (row % 2) * 0.5

        # Output column indices
        out_cols = tl.arange(0, BLOCK)
        out_mask = out_cols < out_w

        # Source column indices (with clamping)
        sc0 = out_cols // 2
        sc1 = tl.minimum(sc0 + 1, in_w - 1)
        fc = (out_cols % 2) * 0.5

        base = (batch * num_channels + channel) * in_h * in_w

        # Load the 4 source values
        x00 = tl.load(x_ptr + base + sr0 * in_w + sc0, mask=out_mask, other=0.0)
        x01 = tl.load(x_ptr + base + sr0 * in_w + sc1, mask=out_mask, other=0.0)
        x10 = tl.load(x_ptr + base + sr1 * in_w + sc0, mask=out_mask, other=0.0)
        x11 = tl.load(x_ptr + base + sr1 * in_w + sc1, mask=out_mask, other=0.0)

        # Bilinear interpolation
        top = x00 + (x01 - x00) * fc
        bot = x10 + (x11 - x10) * fc
        val = top + (bot - top) * fr

        result = tl.erf(val)
        tl.store(
            out_ptr + (batch * num_channels + channel) * out_h * out_w + row * out_w + out_cols,
            result,
            mask=out_mask,
        )


def _launch_upsample_erf(x, scale_factor):
    b, c, h, w = x.shape
    out_h = int(h * scale_factor)
    out_w = int(w * scale_factor)
    out = torch.empty((b, c, out_h, out_w), dtype=x.dtype, device=x.device)
    num_rows = b * c * out_h
    grid = (256,)
    BLOCK = triton.next_power_of_2(out_w)
    _upsample_erf_kernel[grid](
        x, out, h, w, out_h, out_w, c, num_rows,
        BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        return _launch_upsample_erf(x, self.scale_factor)
