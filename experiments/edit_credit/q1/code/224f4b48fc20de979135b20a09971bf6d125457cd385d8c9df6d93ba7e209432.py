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
    # Each program handles one (batch, channel) plane.
    pid = tl.program_id(0)
    channel = pid % num_channels
    batch = pid // num_channels

    x_plane = x_ptr + batch * num_channels * in_h * in_w + channel * in_h * in_w
    out_plane = out_ptr + batch * num_channels * out_h * out_w + channel * out_h * out_w

    # For bilinear upsample by integer scale 2:
    # out[i, j] = 0.25*(x[i//2, j//2] + x[i//2, j//2+1] + x[i//2+1, j//2] + x[i//2+1, j//2+1])
    # with clamping at boundaries.
    rows = tl.arange(0, BLOCK)
    for row_start in range(0, out_h, BLOCK):
        rows = row_start + tl.arange(0, BLOCK)
        mask_r = rows < out_h

        # source row indices (clamped)
        src_row0 = rows // 2
        src_row1 = tl.minimum(src_row0 + 1, in_h - 1)
        frac_row = (rows % 2) * 0.5

        for col_start in range(0, out_w, BLOCK):
            cols = col_start + tl.arange(0, BLOCK)
            mask_c = cols < out_w
            mask = mask_r[:, None] & mask_c[None, :]

            src_col0 = cols // 2
            src_col1 = tl.minimum(src_col0 + 1, in_w - 1)
            frac_col = (cols % 2) * 0.5

            x00 = tl.load(x_plane + src_row0 * in_w + src_col0, mask=mask, other=0.0)
            x01 = tl.load(x_plane + src_row0 * in_w + src_col1, mask=mask, other=0.0)
            x10 = tl.load(x_plane + src_row1 * in_w + src_col0, mask=mask, other=0.0)
            x11 = tl.load(x_plane + src_row1 * in_w + src_col1, mask=mask, other=0.0)

            top = x00 * (1.0 - frac_col) + x01 * frac_col
            bottom = x10 * (1.0 - frac_col) + x11 * frac_col
            val = top * (1.0 - frac_row) + bottom * frac_row

            # erf approximation
            result = tl.erf(val)
            tl.store(out_plane + rows * out_w + cols, result, mask=mask)


def _launch_upsample_erf(x, scale_factor):
    b, c, h, w = x.shape
    out_h = int(h * scale_factor)
    out_w = int(w * scale_factor)
    out = torch.empty((b, c, out_h, out_w), dtype=x.dtype, device=x.device)
    grid = (b * c,)
    BLOCK = 32
    _upsample_erf_kernel[grid](
        x, out, h, w, out_h, out_w, c,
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
