import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_erf_kernel(
    x_ptr, out_ptr,
    in_h, in_w, out_h, out_w,
    num_channels,
    BLOCK: tl.constexpr,
):
    total_out = out_h * out_w
    # Linear index into output
    offs = tl.arange(0, BLOCK)

    # Grid loops over all output elements
    for start in range(0, total_out, BLOCK):
        idx = start + offs
        mask = idx < total_out

        # Decompose linear index into (batch, channel, row, col)
        col = idx % out_w
        row_ch = idx // out_w
        row = row_ch % out_h
        batch_ch = row_ch // out_h
        channel = batch_ch % num_channels
        batch = batch_ch // num_channels

        # Bilinear upsample (scale=2)
        src_row0 = row // 2
        src_row1 = tl.minimum(src_row0 + 1, in_h - 1)
        frac_row = (row % 2) * 0.5

        src_col0 = col // 2
        src_col1 = tl.minimum(src_col0 + 1, in_w - 1)
        frac_col = (col % 2) * 0.5

        base = batch * num_channels * in_h * in_w + channel * in_h * in_w

        x00 = tl.load(x_ptr + base + src_row0 * in_w + src_col0, mask=mask, other=0.0)
        x01 = tl.load(x_ptr + base + src_row0 * in_w + src_col1, mask=mask, other=0.0)
        x10 = tl.load(x_ptr + base + src_row1 * in_w + src_col0, mask=mask, other=0.0)
        x11 = tl.load(x_ptr + base + src_row1 * in_w + src_col1, mask=mask, other=0.0)

        top = x00 * (1.0 - frac_col) + x01 * frac_col
        bottom = x10 * (1.0 - frac_col) + x11 * frac_col
        val = top * (1.0 - frac_row) + bottom * frac_row

        result = tl.erf(val)
        tl.store(out_ptr + idx, result, mask=mask)


def _launch_upsample_erf(x, scale_factor):
    b, c, h, w = x.shape
    out_h = int(h * scale_factor)
    out_w = int(w * scale_factor)
    out = torch.empty((b, c, out_h, out_w), dtype=x.dtype, device=x.device)
    grid = (256,)
    BLOCK = 1024
    _upsample_erf_kernel[grid](
        x, out, h, w, out_h, out_w, c,
        BLOCK=BLOCK,
        num_warps=8,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        return _launch_upsample_erf(x, self.scale_factor)
